# cython: boundscheck=False
# cython: nonecheck=False
# cython: cdivision=True
# cython: wraparound=False
# cython: profile=False
# cython: language_level=3
# cython: language=c++

""" Leapfrog integration in Cython. """


import numpy as np
cimport numpy as np
np.import_array()


from ...potential.potential.cpotential cimport CPotentialWrapper, CPotential, c_gradient, c_nbody_gradient_symplectic
from ...potential.frame import StaticFrame
from ...potential import NullPotential

from libc.stdlib cimport malloc, free
from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_IsValid


# Optional per-step "kick" (e.g. stochastic diffusion) applied at the synchronized
# state. Delivered via a PyCapsule so no diffusion/GSL code is linked into this
# extension; we only need the struct layout to call the function pointer.
from ...dynamics.diffusion.diffusion_kick cimport DiffusionKick


cdef void c_init_velocity(CPotential *p, size_t n, int half_ndim, double t, double dt,
                      double *x_jm1, double *v_jm1, double *v_jm1_2, double *grad) nogil:
    cdef int i, k

    c_gradient(p, n, t, x_jm1, grad)

    for k in range(half_ndim):
        for i in range(n):
            v_jm1_2[i + k * n] = v_jm1[i + k * n] - grad[i + k * n] * dt/2.  # acceleration is minus gradient


cdef void c_leapfrog_step(CPotential *p, size_t n, int half_ndim, double t, double dt,
                            double *x_jm1, double *v_jm1, double *v_jm1_2, double *grad) nogil:
    cdef int i, k

    # full step the positions
    for k in range(half_ndim):
        for i in range(n):
            x_jm1[i + k * n] = x_jm1[i + k * n] + v_jm1_2[i + k * n] * dt

    c_gradient(p, n, t, x_jm1, grad)  # compute gradient at new position

    # step velocity forward by half step, aligned w/ position, then
    #   finish the full step to leapfrog over position
    for k in range(half_ndim):
        for i in range(n):
            v_jm1[i + k * n] = v_jm1_2[i + k * n] - grad[i + k * n] * dt/2.
            v_jm1_2[i + k * n] = v_jm1_2[i + k * n] - grad[i + k * n] * dt


cpdef leapfrog_integrate_hamiltonian(hamiltonian, double [:, ::1] w0, double[::1] t,
                                     int save_all=1, kick_capsule=None):
    """
    w0: shape (ndim, n)
    returns: shape (ndim, [ntimes,] n)

    If ``kick_capsule`` is given (a PyCapsule wrapping a ``DiffusionKick``), a
    stochastic kick is applied to each orbit at the synchronized state every
    ``DiffusionKick.every`` steps (see gala.dynamics.diffusion).
    """

    if not hamiltonian.c_enabled:
        raise TypeError("Input Hamiltonian object does not support C-level access.")

    if not isinstance(hamiltonian.frame, StaticFrame):
        raise TypeError(
            "Leapfrog integration is currently only supported for StaticFrame, "
            f"not {hamiltonian.frame.__class__.__name__}"
        )

    if t.shape[0] < 2:
        raise ValueError("Leapfrog integration needs at least two times.")

    cdef:
        # temporary scalars
        int i, j, k
        int ndim = w0.shape[0]
        int n = w0.shape[1]
        int half_ndim = ndim // 2

        int ntimes = len(t)
        double dt = t[1]-t[0]

        # temporary array containers
        double[:, ::1] grad_v = np.zeros((half_ndim, n))
        double[:, ::1] v_jm1_2 = np.zeros((half_ndim, n))

        # return arrays
        double[:, :, ::1] all_w
        double[:, ::1] tmp_w

        # optional stochastic kick
        DiffusionKick* dk = NULL
        int j_last = 0
        int moved
        double kick_dt
        double x_i[3]
        double v_i[3]
        double dx[3]
        double dv[3]

        # whoa, so many dots
        CPotential* cp = (<CPotentialWrapper>(hamiltonian.potential.c_instance)).cpotential

    if kick_capsule is not None:
        if not PyCapsule_IsValid(kick_capsule, "gala.DiffusionKick"):
            raise TypeError("kick_capsule is not a valid gala.DiffusionKick capsule.")
        if half_ndim != 3:
            raise ValueError(
                "Diffusion kicks are only supported for 3D phase space "
                "(half_ndim == 3)."
            )
        if not dt > 0:
            raise ValueError(
                "The `diffusion` option only supports forward integration (dt > 0)."
            )
        # leapfrog steps with the first interval throughout, so the kick needs a
        # uniform grid to get the right diffusion time
        dts = np.diff(np.asarray(t))
        if not (np.all(np.isfinite(dts)) and np.allclose(dts, dt, rtol=1e-6, atol=0)):
            raise ValueError(
                "The `diffusion` option needs a finite, uniformly spaced time grid."
            )
        dk = <DiffusionKick*>PyCapsule_GetPointer(kick_capsule, "gala.DiffusionKick")

    if save_all:
        all_w = np.empty((ndim, ntimes, n))

        # save initial conditions
        all_w[:, 0, :] = w0

    tmp_w = w0.copy()

    with nogil:
        # first initialize the velocities so they are evolved by a
        #   half step relative to the positions
        c_init_velocity(cp, n, half_ndim, t[0], dt,
                        &tmp_w[0, 0], &tmp_w[half_ndim, 0],
                        &v_jm1_2[0, 0], &grad_v[0, 0])

        for j in range(1, ntimes, 1):
            grad_v[:] = 0.
            c_leapfrog_step(cp, n, half_ndim, t[j], dt,
                            &tmp_w[0, 0], &tmp_w[half_ndim, 0],
                            &v_jm1_2[0, 0],
                            &grad_v[0, 0])

            if dk != NULL and (j - j_last == dk.every or j == ntimes - 1):
                # apply the stochastic kick at the synchronized state (t[j]), every
                # dk.every steps, covering the interval since the last kick (the final
                # partial interval is kicked too). dv is added to both the
                # synchronized velocity (tmp_w) and the half-step-ahead velocity
                # (v_jm1_2) so it propagates. If any position moved, the half-step
                # velocity is rebuilt from the gradient at the kicked positions.
                kick_dt = (j - j_last) * dt
                j_last = j
                moved = 0
                for i in range(n):
                    for k in range(half_ndim):
                        x_i[k] = tmp_w[k, i]
                        v_i[k] = tmp_w[half_ndim + k, i]
                    dk.kick(t[j], kick_dt, x_i, v_i, dx, dv, dk.state, dk.rng)
                    for k in range(half_ndim):
                        if dx[k] != 0.:
                            moved = 1
                        tmp_w[k, i] = tmp_w[k, i] + dx[k]
                        tmp_w[half_ndim + k, i] = tmp_w[half_ndim + k, i] + dv[k]
                        v_jm1_2[k, i] = v_jm1_2[k, i] + dv[k]
                if moved:
                    grad_v[:] = 0.
                    c_init_velocity(cp, n, half_ndim, t[j], dt,
                                    &tmp_w[0, 0], &tmp_w[half_ndim, 0],
                                    &v_jm1_2[0, 0], &grad_v[0, 0])

            if save_all:
                for k in range(ndim):
                    for i in range(n):
                        all_w[k, j, i] = tmp_w[k, i]

    if save_all:
        return np.asarray(t), np.asarray(all_w)
    else:
        return np.asarray(t[-1:]), np.asarray(tmp_w)

# -------------------------------------------------------------------------------------
# N-body stuff - TODO: to be moved, because this is a HACK!

cdef void c_init_velocity_nbody(
    CPotential *p, int half_ndim, double t, double dt,
    CPotential **pots, double *x_nbody_jm1, int nbody, int nbody_i,
    double *x_jm1, double *v_jm1, double *v_jm1_2, double *grad
) nogil:
    cdef int k

    c_gradient(p, 1, t, x_jm1, grad)
    c_nbody_gradient_symplectic(pots, t, x_jm1, x_nbody_jm1, nbody, nbody_i, half_ndim, grad)

    for k in range(half_ndim):
        v_jm1_2[k] = v_jm1[k] - grad[k] * dt/2.  # acceleration is minus gradient


cdef void c_leapfrog_kick_nbody(
    CPotential *p, int half_ndim, double t, double dt,
    CPotential **pots, double *x_nbody_jm1, int nbody, int nbody_i,
    double *x_jm1, double *v_jm1, double *v_jm1_2, double *grad
) nogil:
    cdef int k

    c_gradient(p, 1, t, x_jm1, grad)  # compute gradient at synchronized position
    c_nbody_gradient_symplectic(pots, t, x_jm1, x_nbody_jm1, nbody, nbody_i, half_ndim, grad)

    # step velocity forward by half step, aligned w/ position, then
    #   finish the full step to leapfrog over position
    for k in range(half_ndim):
        v_jm1[k] = v_jm1_2[k] - grad[k] * dt/2.
        v_jm1_2[k] = v_jm1_2[k] - grad[k] * dt


cdef void c_leapfrog_step_nbody(
    CPotential *p, int half_ndim, double t, double dt,
    CPotential **pots, double *x_nbody_jm1, int nbody, int nbody_i,
    double *x_jm1, double *v_jm1, double *v_jm1_2, double *grad
) nogil:
    cdef int k

    # full step the positions
    for k in range(half_ndim):
        x_jm1[k] = x_jm1[k] + v_jm1_2[k] * dt

    c_leapfrog_kick_nbody(
        p, half_ndim, t, dt, pots, x_nbody_jm1, nbody, nbody_i,
        x_jm1, v_jm1, v_jm1_2, grad
    )


cpdef leapfrog_integrate_nbody(hamiltonian, double [:, ::1] w0, double[::1] t,
                               list particle_potentials, int save_all=1):
    """
    CAUTION: Interpretation of axes is different here! We need the
    arrays to be C ordered and easy to iterate over, so here the
    axes are (norbits, ndim).
    """

    if not hamiltonian.c_enabled:
        raise TypeError("Input Hamiltonian object does not support C-level access.")

    if not isinstance(hamiltonian.frame, StaticFrame):
        raise TypeError(
            "Leapfrog integration is currently only supported for StaticFrame, "
            f"not {hamiltonian.frame.__class__.__name__}"
        )

    if t.shape[0] < 2:
        raise ValueError("Leapfrog integration needs at least two times.")

    cdef:
        # temporary scalars
        int i, j, k
        int n = w0.shape[0]
        int ndim = w0.shape[1]
        int half_ndim = ndim // 2

        int ntimes = len(t)
        double dt = t[1]-t[0]

        # temporary array containers
        double[::1] grad = np.zeros(half_ndim)
        double[:, ::1] v_jm1_2 = np.zeros((n, half_ndim))

        # return arrays
        double[:, :, ::1] all_w
        double[:, ::1] tmp_w = np.zeros((n, ndim))

        # whoa, so many dots
        CPotential* cp = (<CPotentialWrapper>(hamiltonian.potential.c_instance)).cpotential
        CPotential **c_particle_potentials = NULL
        unsigned nbody = 0

    if save_all:
        all_w = np.zeros((ntimes, n, ndim))

        # save initial conditions
        all_w[0, :, :] = w0.copy()

    for pot in particle_potentials:
        if not isinstance(pot, NullPotential):
            nbody += 1

    # Dynamically allocate memory for particle potentials
    c_particle_potentials = <CPotential**>malloc(n * sizeof(CPotential*))
    if c_particle_potentials == NULL:
        raise MemoryError("Failed to allocate memory for particle potentials")

    try:
        # Extract the CPotential objects from the particle potentials.
        for i in range(n):
            c_particle_potentials[i] = (<CPotentialWrapper>(particle_potentials[i].c_instance)).cpotential

        tmp_w = w0.copy()

        with nogil:
            # first initialize the velocities so they are evolved by a
            #   half step relative to the positions
            for i in range(n):
                c_init_velocity_nbody(cp, half_ndim, t[0], dt,
                                    c_particle_potentials, &tmp_w[0, 0], nbody, i,
                                    &tmp_w[i, 0], &tmp_w[i, half_ndim],
                                    &v_jm1_2[i, 0], &grad[0])

            for j in range(1, ntimes, 1):
                # Drift all particles before evaluating mutual N-body forces so
                # every particle sees synchronized positions at t[j].
                for i in range(n):
                    for k in range(half_ndim):
                        tmp_w[i, k] = tmp_w[i, k] + v_jm1_2[i, k] * dt

                for i in range(n):
                    for k in range(half_ndim):
                        grad[k] = 0.

                    c_leapfrog_kick_nbody(cp, half_ndim, t[j], dt,
                                          c_particle_potentials, &tmp_w[0, 0], nbody, i,
                                          &tmp_w[i, 0], &tmp_w[i, half_ndim],
                                          &v_jm1_2[i, 0],
                                          &grad[0])

                    if save_all:
                        for k in range(ndim):
                            all_w[j, i, k] = tmp_w[i, k]

        if save_all:
            return_val = (np.asarray(t), np.asarray(all_w))
        else:
            return_val = (np.asarray(t[-1:]), np.asarray(tmp_w))

        return return_val

    finally:
        # Clean up allocated memory
        if c_particle_potentials != NULL:
            free(c_particle_potentials)
