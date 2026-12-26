//! Request objects for non-blocking operations
//!
//! Non-blocking operations such as `immediate_send()` return request objects that borrow any
//! buffers involved in the operation so as to ensure proper access restrictions. In order to
//! release the borrowed buffers from the request objects, a completion operation such as
//! [`wait()`](struct.Request.html#method.wait) or [`test()`](struct.Request.html#method.test) must
//! be used on the request object.
//!
//! **Note:** If the `Request` is dropped (as opposed to calling `wait` or `test` explicitly), the
//! program will panic.
//!
//! To enforce this rule, every request object must be registered to some pre-existing
//! [`Scope`](trait.Scope.html).  At the end of a `Scope`, all its remaining requests will be waited
//! for until completion.  Scopes can be created using either [`scope`](fn.scope.html) or
//! [`StaticScope`](struct.StaticScope.html).
//!
//! To handle request completion in an RAII style, a request can be wrapped in either
//! [`WaitGuard`](struct.WaitGuard.html) or [`CancelGuard`](struct.CancelGuard.html), which will
//! follow the respective policy for completing the operation.  When the guard is dropped, the
//! request will be automatically unregistered from its `Scope`.
//!
//! # Unfinished features
//!
//! - **3.7**: Nonblocking mode:
//!   - Completion, `MPI_Waitall()`, `MPI_Waitsome()`,
//!     `MPI_Testany()`, `MPI_Testall()`, `MPI_Testsome()`, `MPI_Request_get_status()`
//! - **3.8**:
//!   - Cancellation, `MPI_Test_cancelled()`

use std::{
    cell::Cell,
    fmt,
    marker::PhantomData,
    mem::{self, MaybeUninit},
    os::raw::c_int,
    ptr,
};

use crate::{
    ffi,
    ffi::{MPI_Request, MPI_Status},
    point_to_point::Status,
    raw::traits::*,
    with_uninitialized,
};

/// Check if the request is `MPI_REQUEST_NULL`.
fn is_null(request: MPI_Request) -> bool {
    request == ffi::RSMPI_REQUEST_NULL_fn()
}

/// A request object for a non-blocking operation registered with a `Scope` of lifetime `'a`
///
/// The `Scope` is needed to ensure that all buffers associated request will outlive the request
/// itself, even if the destructor of the request fails to run.
///
/// # Panics
///
/// Panics if the request object is dropped.  To prevent this, call `wait`, `wait_without_status`,
/// or `test`.  Alternatively, wrap the request inside a `WaitGuard` or `CancelGuard`.
///
/// # Examples
///
/// See `examples/immediate.rs`
///
/// # Standard section(s)
///
/// 3.7.1
#[must_use]
pub struct Request<'a, D: ?Sized, S: Scope<'a> = StaticScope> {
    request: MPI_Request,
    data: &'a D,
    scope: S,
    phantom: PhantomData<Cell<&'a ()>>,
}

impl<'a, D: ?Sized, S: Scope<'a>> fmt::Debug for Request<'a, D, S>
where
    D: fmt::Debug,
{
    fn fmt(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter
            .debug_struct("Request")
            .field("request", &self.request)
            .field("data", &self.data)
            .finish()
    }
}

unsafe impl<'a, D: ?Sized, S: Scope<'a>> AsRaw for Request<'a, D, S> {
    type Raw = MPI_Request;
    fn as_raw(&self) -> Self::Raw {
        self.request
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> Drop for Request<'a, D, S> {
    fn drop(&mut self) {
        panic!("request was dropped without being completed");
    }
}

/// Wait for the completion of one of the requests in the vector,
/// returns the index of the request completed and the status of the request.
///
/// The completed request is removed from the vector of requests.
///
/// If no Request is active None is returned.
///
/// # Examples
///
/// See `examples/wait_any.rs`
pub fn wait_any<'a, D: ?Sized, S: Scope<'a>>(
    requests: &mut Vec<Request<'a, D, S>>,
) -> Option<(usize, Status)> {
    let mut mpi_requests: Vec<_> = requests.iter().map(|r| r.as_raw()).collect();
    let mut index: i32 = ffi::RSMPI_UNDEFINED_fn();
    let size: i32 = mpi_requests
        .len()
        .try_into()
        .expect("Error while casting usize to i32");
    let status;
    unsafe {
        status = Status::from_raw(
            with_uninitialized(|s| {
                ffi::MPI_Waitany(size, mpi_requests.as_mut_ptr(), &mut index, s);
                s
            })
            .1,
        );
    }
    if index != ffi::RSMPI_UNDEFINED_fn() {
        let u_index: usize = index.try_into().expect("Error while casting i32 to usize");
        assert!(is_null(mpi_requests[u_index]));
        let r = requests.remove(u_index);
        unsafe {
            r.into_raw();
        }
        Some((u_index, status))
    } else {
        None
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> Request<'a, D, S> {
    /// Construct a request object from the raw MPI type.
    ///
    /// # Requirements
    ///
    /// - The request is a valid, active request.  It must not be `MPI_REQUEST_NULL`.
    /// - The request must not be persistent.
    /// - All buffers associated with the request must outlive `'a`.
    /// - The request must not be registered with the given scope.
    ///
    /// # Safety
    /// - `request` must be a live MPI object.
    /// - `request` must not be used after calling `from_raw`.
    /// - Any buffers owned by `request` must live longer than `scope`.
    pub unsafe fn from_raw(request: MPI_Request, data: &'a D, scope: S) -> Self {
        debug_assert!(!is_null(request));
        scope.register();
        Self {
            request,
            data,
            scope,
            phantom: Default::default(),
        }
    }

    /// Unregister the request object from its scope and deconstruct it into its raw parts.
    ///
    /// This is unsafe because the request may outlive its associated buffers.
    ///
    /// # Safety
    /// - The returned `MPI_Request` must be completed within the lifetime of the returned scope.
    pub unsafe fn into_raw(self) -> (MPI_Request, &'a D, S) {
        let request = ptr::read(&self.request);
        let data = ptr::read(&self.data);
        let scope = ptr::read(&self.scope);
        let _ = ptr::read(&self.phantom);
        mem::forget(self);
        scope.unregister();
        (request, data, scope)
    }

    /// Wait for the request to finish and unregister the request object from its scope.
    /// If provided, the status is written to the referent of the given reference.
    /// The referent `MPI_Status` object is never read. Also returns the data
    /// reference.
    fn wait_with(self, status: *mut MPI_Status) -> &'a D {
        unsafe {
            let (mut request, data, _) = self.into_raw();
            ffi::MPI_Wait(&mut request, status);
            assert!(is_null(request)); // persistent requests are not supported
            data
        }
    }

    /// Wait for the request to finish, unregister it, and return the data
    /// reference.
    pub fn wait_for_data(self) -> &'a D {
        // TODO: Just ignores the status for now, but this info might be needed.
        self.wait_with(ffi::RSMPI_STATUS_IGNORE_fn())
    }

    /// Wait for an operation to finish.
    ///
    /// Will block execution of the calling thread until the associated operation has finished.
    ///
    /// # Examples
    ///
    /// See `examples/immediate.rs`
    ///
    /// # Standard section(s)
    ///
    /// 3.7.3
    pub fn wait(self) -> Status {
        unsafe { Status::from_raw(with_uninitialized(|status| self.wait_with(status)).1) }
    }

    /// Wait for an operation to finish, but don’t bother retrieving the `Status` information.
    ///
    /// Will block execution of the calling thread until the associated operation has finished.
    ///
    /// # Standard section(s)
    ///
    /// 3.7.3
    pub fn wait_without_status(self) {
        self.wait_with(ffi::RSMPI_STATUS_IGNORE_fn());
    }

    /// Test whether an operation has finished.
    ///
    /// If the operation has finished, `Status` is returned.  Otherwise returns the unfinished
    /// `Request`.
    ///
    /// # Examples
    ///
    /// See `examples/immediate.rs`
    ///
    /// # Standard section(s)
    ///
    /// 3.7.3
    pub fn test(self) -> Result<Status, Self> {
        unsafe {
            let mut status = MaybeUninit::zeroed();
            let mut request = self.as_raw();

            let (_, flag) =
                with_uninitialized(|flag| ffi::MPI_Test(&mut request, flag, status.as_mut_ptr()));
            if flag != 0 {
                assert!(is_null(request)); // persistent requests are not supported
                let (_, _data, _) = self.into_raw();
                Ok(Status::from_raw(status.assume_init()))
            } else {
                Err(self)
            }
        }
    }

    /// Test whether an operation has finished.
    ///
    /// If the operation has finished, a tuple (`Status`, saved_data) is returned.
    /// Otherwise returns the unfinished `Request`.
    ///
    /// # Examples
    ///
    /// See `examples/immediate.rs`
    ///
    /// # Standard section(s)
    ///
    /// 3.7.3
    pub fn test_with_data(self) -> Result<(Status, &'a D), Self> {
        unsafe {
            let mut status = MaybeUninit::zeroed();
            let mut request = self.as_raw();

            let (_, flag) =
                with_uninitialized(|flag| ffi::MPI_Test(&mut request, flag, status.as_mut_ptr()));
            if flag != 0 {
                assert!(is_null(request)); // persistent requests are not supported
                let (_, data, _) = self.into_raw();
                Ok((Status::from_raw(status.assume_init()), data))
            } else {
                Err(self)
            }
        }
    }

    /// Initiate cancellation of the request.
    ///
    /// The MPI implementation is not guaranteed to fulfill this operation.  It may not even be
    /// valid for certain types of requests.  In the future, the MPI forum may [deprecate
    /// cancellation of sends][mpi26] entirely.
    ///
    /// [mpi26]: https://github.com/mpi-forum/mpi-issues/issues/26
    ///
    /// # Examples
    ///
    /// See `examples/immediate.rs`
    ///
    /// # Standard section(s)
    ///
    /// 3.8.4
    pub fn cancel(&self) {
        let mut request = self.as_raw();
        unsafe {
            ffi::MPI_Cancel(&mut request);
        }
    }

    /// Reduce the scope of a request.
    pub fn shrink_scope_to<'b, S2>(self, scope: S2) -> Request<'b, D, S2>
    where
        'a: 'b,
        S2: Scope<'b>,
    {
        unsafe {
            let (request, data, _) = self.into_raw();
            Request::from_raw(request, data, scope)
        }
    }
}

/// Guard object that waits for the completion of an operation when it is dropped
///
/// The guard can be constructed or deconstructed using the `From` and `Into` traits.
///
/// # Examples
///
/// See `examples/immediate.rs`
#[derive(Debug)]
pub struct WaitGuard<'a, D: ?Sized, S: Scope<'a> = StaticScope>(Option<Request<'a, D, S>>);

impl<'a, D: ?Sized, S: Scope<'a>> Drop for WaitGuard<'a, D, S> {
    fn drop(&mut self) {
        self.0.take().expect("invalid WaitGuard").wait();
    }
}

unsafe impl<'a, D: ?Sized, S: Scope<'a>> AsRaw for WaitGuard<'a, D, S> {
    type Raw = MPI_Request;
    fn as_raw(&self) -> Self::Raw {
        self.0.as_ref().expect("invalid WaitGuard").as_raw()
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> From<WaitGuard<'a, D, S>> for Request<'a, D, S> {
    fn from(mut guard: WaitGuard<'a, D, S>) -> Self {
        let req = guard.0.take().expect("invalid WaitGuard");
        // `WaitGuard::drop` waits on the request it holds and expects it to still be
        // present. The request has been moved out above, so disarm the guard instead of
        // letting it be dropped and panic.
        mem::forget(guard);
        req
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> From<Request<'a, D, S>> for WaitGuard<'a, D, S> {
    fn from(req: Request<'a, D, S>) -> Self {
        WaitGuard(Some(req))
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> WaitGuard<'a, D, S> {
    fn cancel(&self) {
        if let Some(ref req) = self.0 {
            req.cancel();
        }
    }
}

/// Guard object that tries to cancel and waits for the completion of an operation when it is
/// dropped
///
/// The guard can be constructed or deconstructed using the `From` and `Into` traits.
///
/// # Examples
///
/// See `examples/immediate.rs`
#[derive(Debug)]
pub struct CancelGuard<'a, D: ?Sized, S: Scope<'a> = StaticScope>(WaitGuard<'a, D, S>);

impl<'a, D: ?Sized, S: Scope<'a>> Drop for CancelGuard<'a, D, S> {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> From<CancelGuard<'a, D, S>> for WaitGuard<'a, D, S> {
    fn from(guard: CancelGuard<'a, D, S>) -> Self {
        unsafe {
            let inner = ptr::read(&guard.0);
            mem::forget(guard);
            inner
        }
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> From<WaitGuard<'a, D, S>> for CancelGuard<'a, D, S> {
    fn from(guard: WaitGuard<'a, D, S>) -> Self {
        CancelGuard(guard)
    }
}

impl<'a, D: ?Sized, S: Scope<'a>> From<Request<'a, D, S>> for CancelGuard<'a, D, S> {
    fn from(req: Request<'a, D, S>) -> Self {
        CancelGuard(WaitGuard::from(req))
    }
}

/// A common interface for [`LocalScope`](struct.LocalScope.html) and
/// [`StaticScope`](struct.StaticScope.html) used internally by the `request` module.
///
/// This trait is an implementation detail.  You shouldn’t have to use or implement this trait.
///
/// # Safety
///
/// Implementors must maintain the scope's request bookkeeping so that every request registered
/// with the scope is unregistered before the scope ends.
pub unsafe trait Scope<'a> {
    /// Registers a request with the scope.
    fn register(&self);

    /// Unregisters a request from the scope.
    ///
    /// # Safety
    /// DO NOT IMPLEMENT
    unsafe fn unregister(&self);
}

/// The scope that lasts as long as the entire execution of the program
///
/// Unlike `LocalScope<'a>`, `StaticScope` does not require any bookkeeping on the requests as every
/// request associated with a `StaticScope` can live as long as they please.
///
/// A `StaticScope` can be created simply by calling the `StaticScope` constructor.
///
/// # Invariant
///
/// For any `Request` registered with a `StaticScope`, its associated buffers must be `'static`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct StaticScope;

unsafe impl Scope<'static> for StaticScope {
    fn register(&self) {}

    unsafe fn unregister(&self) {}
}

/// A temporary scope that lasts no more than the lifetime `'a`
///
/// Use `LocalScope` for to perform requests with temporary buffers.
///
/// To obtain a `LocalScope`, use the [`scope`](fn.scope.html) function.
///
/// # Invariant
///
/// For any `Request` registered with a `LocalScope<'a>`, its associated buffers must outlive `'a`.
///
/// # Panics
///
/// When `LocalScope` is dropped, it will panic if there are any lingering `Requests` that have not
/// yet been completed.
#[derive(Debug)]
pub struct LocalScope<'a> {
    num_requests: Cell<usize>,
    phantom: PhantomData<Cell<&'a ()>>, // Cell needed to ensure 'a is invariant
}

#[cold]
fn abort_on_unhandled_request() {
    let _ = std::panic::catch_unwind(|| {
        panic!("at least one request was dropped without being completed");
    });

    // There's no way to tell MPI to release the buffers that were passed to it. Therefore
    // we must abort execution.
    std::process::abort();
}

impl<'a> Drop for LocalScope<'a> {
    fn drop(&mut self) {
        if self.num_requests.get() != 0 {
            abort_on_unhandled_request();
        }
    }
}

unsafe impl<'a> Scope<'a> for &LocalScope<'a> {
    fn register(&self) {
        self.num_requests.set(self.num_requests.get() + 1)
    }

    unsafe fn unregister(&self) {
        self.num_requests.set(
            self.num_requests
                .get()
                .checked_sub(1)
                .expect("unregister has been called more times than register"),
        )
    }
}

/// Used to create a [`LocalScope`](struct.LocalScope.html)
///
/// The function creates a `LocalScope` and then passes it into the given
/// closure as an argument.
///
/// For safety reasons, all variables and buffers associated with a request
/// must exist *outside* the scope with which the request is registered.
///
/// It is typically used like this:
///
/// ```
/// /* declare variables and buffers here ... */
/// mpi::request::scope(|scope| { /* perform sends and/or receives using 'scope' */ });
/// /* at end of scope, panic if there are requests that have not yet completed */
/// ```
///
/// # Examples
///
/// See `examples/immediate.rs`
pub fn scope<'a, F, R>(f: F) -> R
where
    F: FnOnce(&LocalScope<'a>) -> R,
{
    f(&LocalScope {
        num_requests: Default::default(),
        phantom: Default::default(),
    })
}

/// Create a scope for handling multiple request completion (such as wait_any(),
/// test_any(), test_some(), etc.). This takes a reserve amount indicating the
/// estimated amount of requests and a closure which will be called and passed a
/// (scope, RequestCollection).
///
/// Note: Both the RequestCollection and the scope abort the process on drop if not
/// all requests have completed. Care must be taken to ensure that all requests have
/// completed. See the `incomplete()` method for checking the number of
/// outstanding requests.
pub fn multiple_scope<'a, F, R, D>(reserve: usize, f: F) -> R
where
    D: 'a + ?Sized,
    F: FnOnce(&LocalScope<'a>, &mut RequestCollection<'a, D>) -> R,
{
    f(
        &LocalScope {
            num_requests: Default::default(),
            phantom: Default::default(),
        },
        &mut RequestCollection::new(reserve),
    )
}

/// Request collection for managing multiple requests at the same time.
///
/// Created via [`multiple_scope`]. Once all requests in the collection have completed (or when the
/// collection is empty), [`wait_any`](Self::wait_any) and [`test_any`](Self::test_any) return
/// `None`, and [`wait_some`](Self::wait_some) and [`test_some`](Self::test_some) return
/// immediately with `result` empty.
pub struct RequestCollection<'a, D: ?Sized> {
    /// Array of requests
    requests: Vec<MPI_Request>,
    /// List of data buffers attached to each request
    data: Vec<Option<&'a D>>,
    /// Request statuses
    statuses: Vec<MaybeUninit<MPI_Status>>,
    /// Pre-allocated indices buffer for use with testsome(), waitsome(), etc.
    indices: Vec<c_int>,
}

impl<'a, D: ?Sized> RequestCollection<'a, D> {
    /// Create a new RequestBuffer with a reserved size.
    fn new(reserve: usize) -> RequestCollection<'a, D> {
        let mut requests = vec![];
        let mut data = vec![];
        let mut statuses = vec![];
        let mut indices = vec![];
        requests.reserve(reserve);
        data.reserve(reserve);
        statuses.reserve(reserve);
        indices.reserve(reserve);
        RequestCollection {
            requests,
            data,
            statuses,
            indices,
        }
    }

    /// Return the total number of requests that are incomplete.
    pub fn incomplete(&self) -> usize {
        self.data
            .iter()
            .map(|data| if data.is_some() { 1 } else { 0 })
            .sum()
    }

    /// Add the request to the collection. This unregisters the request from the
    /// scope. The collection then ensures that the request has completed.
    pub fn add<S>(&mut self, req: Request<'a, D, S>) -> usize
    where
        S: Scope<'a>,
    {
        let i = self.requests.len();
        let (req, data, _) = unsafe { req.into_raw() };
        self.requests.push(req);
        self.data.push(Some(data));
        self.statuses.push(MaybeUninit::<MPI_Status>::zeroed());
        self.indices.push(0);
        i
    }

    /// Complete a single request reported by `MPI_Waitany` or `MPI_Testany`.
    fn complete_any(
        &mut self,
        index: c_int,
        status: MPI_Status,
        undefined: c_int,
        request_null: MPI_Request,
    ) -> Option<(usize, Status, &'a D)> {
        if index == undefined {
            return None;
        }
        let i: usize = index.try_into().expect("could not cast c_int to usize");
        assert!(self.requests[i] == request_null);
        self.data[i]
            .take()
            .map(|data| (i, Status::from_raw(status), data))
    }

    fn wait_any_with<F>(
        &mut self,
        undefined: c_int,
        request_null: MPI_Request,
        wait: F,
    ) -> Option<(usize, Status, &'a D)>
    where
        F: FnOnce(c_int, *mut MPI_Request, *mut c_int, *mut MPI_Status) -> c_int,
    {
        let mut i: c_int = undefined;
        let count: c_int = self
            .requests
            .len()
            .try_into()
            .expect("could not cast usize to c_int");
        let (_res, status) = unsafe {
            with_uninitialized(|status| wait(count, self.requests.as_mut_ptr(), &mut i, status))
        };

        self.complete_any(i, status, undefined, request_null)
    }

    fn test_any_with<F>(
        &mut self,
        undefined: c_int,
        request_null: MPI_Request,
        test: F,
    ) -> Option<(usize, Status, &'a D)>
    where
        F: FnOnce(c_int, *mut MPI_Request, *mut c_int, *mut c_int, *mut MPI_Status) -> c_int,
    {
        let n: c_int = self
            .requests
            .len()
            .try_into()
            .expect("could not cast usize to c_int");
        let mut i: c_int = undefined;
        let mut flag: c_int = 0;
        let (_, status) = unsafe {
            with_uninitialized(|status| {
                test(n, self.requests.as_mut_ptr(), &mut i, &mut flag, status)
            })
        };

        if flag != 0 {
            self.complete_any(i, status, undefined, request_null)
        } else {
            None
        }
    }

    fn some_with<F>(
        &mut self,
        result: &mut Vec<(usize, Status, &'a D)>,
        undefined: c_int,
        request_null: MPI_Request,
        poll: F,
    ) where
        F: FnOnce(c_int, *mut MPI_Request, *mut c_int, *mut c_int, *mut MPI_Status) -> c_int,
    {
        result.clear();
        let n: c_int = self
            .requests
            .len()
            .try_into()
            .expect("could not cast usize to c_int");
        let mut count: c_int = undefined;
        // NOTE: not using the return value here
        poll(
            n,
            self.requests.as_mut_ptr(),
            &mut count,
            self.indices.as_mut_ptr(),
            self.statuses.as_mut_ptr().cast::<MPI_Status>(),
        );

        if count == undefined {
            return;
        }

        let count: usize = count.try_into().expect("could not cast c_int to usize");
        result.reserve(count);
        for i in 0..count {
            let idx: usize = self.indices[i]
                .try_into()
                .expect("could not cast c_int to usize");
            // Persistent requests check
            assert!(self.requests[idx] == request_null);
            if let Some(data) = self.data[idx].take() {
                // MPI-4.1 section 3.7.5: the status of the i-th completion is at
                // `array_of_statuses[i]`, not at the request's own index.
                let status = unsafe { self.statuses[i].assume_init() };
                let status = Status::from_raw(status);
                result.push((idx, status, data));
            }
        }
    }

    /// Wait for any request to complete, returning `Some((request_index, status, saved_data))`.
    ///
    /// Returns `None` immediately if the collection has no active requests (either empty or all
    /// requests have already completed, in which case MPI returns `MPI_UNDEFINED`).
    ///
    /// # Standard section(s)
    ///
    /// 3.7.5
    pub fn wait_any(&mut self) -> Option<(usize, Status, &'a D)> {
        self.wait_any_with(
            ffi::RSMPI_UNDEFINED_fn(),
            ffi::RSMPI_REQUEST_NULL_fn(),
            |count, requests, index, status| unsafe {
                ffi::MPI_Waitany(count, requests, index, status)
            },
        )
    }

    /// Wait for at least one request to complete, filling `result` with
    /// `(request_index, status, saved_data)` for each completed request.
    ///
    /// Always clears `result` first. If the collection has no active requests (either empty or all
    /// requests have already completed, in which case MPI returns `MPI_UNDEFINED`), returns
    /// immediately with `result` empty.
    ///
    /// # Standard section(s)
    ///
    /// 3.7.5
    pub fn wait_some(&mut self, result: &mut Vec<(usize, Status, &'a D)>) {
        self.some_with(
            result,
            ffi::RSMPI_UNDEFINED_fn(),
            ffi::RSMPI_REQUEST_NULL_fn(),
            |incount, requests, outcount, indices, statuses| unsafe {
                ffi::MPI_Waitsome(incount, requests, outcount, indices, statuses)
            },
        );
    }

    /// Wait for all requests to complete, putting (request_index, status, saved_data)
    /// into result for every completed request.
    pub fn wait_all(&mut self, result: &mut Vec<(usize, Status, &'a D)>) {
        let _res = unsafe {
            ffi::MPI_Waitall(
                self.requests
                    .len()
                    .try_into()
                    .expect("could not cast usize to c_int"),
                self.requests.as_mut_ptr(),
                self.statuses.as_mut_ptr() as *mut MPI_Status,
            )
        };

        result.clear();
        result.reserve(self.requests.len());
        for i in 0..self.requests.len() {
            if let Some(data) = self.data[i].take() {
                let status = unsafe { self.statuses[i].assume_init() };
                let status = Status::from_raw(status);
                result.push((i, status, data));
            }
        }
    }

    /// Test for the completion of any request, returning `Some((request_index, status, saved_data))`
    /// if one completed.
    ///
    /// Returns `None` if no active request has completed yet, or if the collection has no active
    /// requests (either empty or all requests have already completed, in which case MPI returns
    /// `flag = true` and `index = MPI_UNDEFINED`).
    ///
    /// # Standard section(s)
    ///
    /// 3.7.5
    pub fn test_any(&mut self) -> Option<(usize, Status, &'a D)> {
        self.test_any_with(
            ffi::RSMPI_UNDEFINED_fn(),
            ffi::RSMPI_REQUEST_NULL_fn(),
            |count, requests, index, flag, status| unsafe {
                ffi::MPI_Testany(count, requests, index, flag, status)
            },
        )
    }

    /// Test for the completion of some requests, filling `result` with
    /// `(request_index, status, saved_data)` for each completed request.
    ///
    /// Always clears `result` first. If no active request has completed yet (`outcount == 0`), or if
    /// the collection has no active requests (either empty or all requests have already completed,
    /// in which case MPI returns `outcount = MPI_UNDEFINED`), returns immediately with `result`
    /// empty.
    ///
    /// # Standard section(s)
    ///
    /// 3.7.5
    pub fn test_some(&mut self, result: &mut Vec<(usize, Status, &'a D)>) {
        self.some_with(
            result,
            ffi::RSMPI_UNDEFINED_fn(),
            ffi::RSMPI_REQUEST_NULL_fn(),
            |incount, requests, outcount, indices, statuses| unsafe {
                ffi::MPI_Testsome(incount, requests, outcount, indices, statuses)
            },
        );
    }

    /// Test for the completion of all requests. Saved data used by the
    /// completed requests is stored in the result buffer.
    pub fn test_all(&mut self, result: &mut Vec<(usize, Status, &'a D)>) -> bool {
        // MPI_Testall takes a c_int count; request counts fit the MPI count type.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n = self.requests.len() as c_int;
        let mut flag = 0;
        unsafe {
            ffi::MPI_Testall(
                n,
                self.requests.as_mut_ptr(),
                &mut flag,
                self.statuses.as_mut_ptr() as *mut MPI_Status,
            );
        }

        result.clear();
        result.reserve(self.requests.len());
        if flag != 0 {
            for i in 0..self.requests.len() {
                if let Some(data) = self.data[i].take() {
                    let status = unsafe { self.statuses[i].assume_init() };
                    result.push((i, Status::from_raw(status), data));
                }
            }
            true
        } else {
            false
        }
    }
}

/// Drop implementation to ensure that all requests have actually completed.
impl<'a, D: ?Sized> Drop for RequestCollection<'a, D> {
    fn drop(&mut self) {
        if !self.data.iter().all(|c| c.is_none()) {
            // A panic here would unwind past the point where the borrowed buffers can be
            // kept alive, while MPI may still be reading or writing them. The scope's drop
            // aborts for the same reason, so use the same path.
            abort_on_unhandled_request();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Value of `MPI_UNDEFINED` in MPICH, Open MPI, and the MPI 5.0 Standard ABI.
    const TEST_UNDEFINED: c_int = -32766;

    /// Construct a dummy `MPI_Request` handle from a small byte tag (`0` = null, non-zero = active).
    /// Valid across every backend (`c_int`, `usize`, or raw pointer); test mocks never dereference
    /// the handle and only compare it by value.
    fn fake_request(tag: u8) -> MPI_Request {
        let mut req = MaybeUninit::<MPI_Request>::zeroed();
        unsafe {
            ptr::write(req.as_mut_ptr().cast::<u8>(), tag);
            req.assume_init()
        }
    }

    fn fake_status(source: c_int, tag: c_int) -> MPI_Status {
        let mut raw = unsafe { MaybeUninit::<MPI_Status>::zeroed().assume_init() };
        raw.MPI_SOURCE = source;
        raw.MPI_TAG = tag;
        raw
    }

    fn push_mock<'a, D: ?Sized>(
        coll: &mut RequestCollection<'a, D>,
        req: MPI_Request,
        data: &'a D,
    ) -> usize {
        let i = coll.requests.len();
        coll.requests.push(req);
        coll.data.push(Some(data));
        coll.statuses.push(MaybeUninit::<MPI_Status>::zeroed());
        coll.indices.push(0);
        i
    }

    fn all_null(count: c_int, requests: *mut MPI_Request, null_req: MPI_Request) -> bool {
        let n = usize::try_from(count).expect("non-negative count");
        (0..n).all(|k| unsafe { *requests.add(k) == null_req })
    }

    #[test]
    fn wait_any_handles_mpi_undefined_on_empty_and_exhausted_collection() {
        let null_req = fake_request(0);

        // Empty collection: MPI_Waitany returns index = MPI_UNDEFINED immediately.
        let mut empty = RequestCollection::<i32>::new(0);
        let res = empty.wait_any_with(TEST_UNDEFINED, null_req, |count, _, index, status| {
            assert_eq!(count, 0);
            unsafe {
                *index = TEST_UNDEFINED;
                *status = fake_status(-1, -1);
            }
            0
        });
        assert!(res.is_none());

        // Non-empty collection: complete both requests, then call again once all handles are null.
        let (d0, d1) = (10i32, 20i32);
        let mut coll = RequestCollection::<i32>::new(2);
        assert_eq!(push_mock(&mut coll, fake_request(1), &d0), 0);
        assert_eq!(push_mock(&mut coll, fake_request(2), &d1), 1);
        assert_eq!(coll.incomplete(), 2);

        let first = coll.wait_any_with(TEST_UNDEFINED, null_req, |count, reqs, index, status| {
            assert_eq!(count, 2);
            unsafe {
                *reqs.add(1) = null_req;
                *index = 1;
                *status = fake_status(2, 42);
            }
            0
        });
        let (idx, st, val) = first.expect("request 1 should complete");
        assert_eq!((idx, st.source_rank(), st.tag(), *val), (1, 2, 42, 20));
        assert_eq!(coll.incomplete(), 1);

        let second = coll.wait_any_with(TEST_UNDEFINED, null_req, |count, reqs, index, status| {
            assert_eq!(count, 2);
            unsafe {
                assert!(*reqs.add(1) == null_req);
                *reqs = null_req;
                *index = 0;
                *status = fake_status(1, 7);
            }
            0
        });
        let (idx, st, val) = second.expect("request 0 should complete");
        assert_eq!((idx, st.source_rank(), st.tag(), *val), (0, 1, 7, 10));
        assert_eq!(coll.incomplete(), 0);

        // All requests are now MPI_REQUEST_NULL: MPI_Waitany returns MPI_UNDEFINED.
        let after = coll.wait_any_with(TEST_UNDEFINED, null_req, |count, reqs, index, status| {
            assert!(all_null(count, reqs, null_req));
            unsafe {
                *index = TEST_UNDEFINED;
                *status = fake_status(-1, -1);
            }
            0
        });
        assert!(after.is_none());
    }

    #[test]
    fn test_any_handles_flag_zero_and_mpi_undefined() {
        let null_req = fake_request(0);

        // Empty collection: MPI_Testany returns flag = true (1) and index = MPI_UNDEFINED.
        let mut empty = RequestCollection::<i32>::new(0);
        let res = empty.test_any_with(TEST_UNDEFINED, null_req, |count, _, index, flag, status| {
            assert_eq!(count, 0);
            unsafe {
                *flag = 1;
                *index = TEST_UNDEFINED;
                *status = fake_status(-1, -1);
            }
            0
        });
        assert!(res.is_none());

        let d0 = 99i32;
        let mut coll = RequestCollection::<i32>::new(1);
        assert_eq!(push_mock(&mut coll, fake_request(1), &d0), 0);

        // Active request not yet complete: flag = 0.
        let pending = coll.test_any_with(TEST_UNDEFINED, null_req, |count, _, index, flag, _| {
            assert_eq!(count, 1);
            unsafe {
                *flag = 0;
                *index = TEST_UNDEFINED;
            }
            0
        });
        assert!(pending.is_none());
        assert_eq!(coll.incomplete(), 1);

        // Active request completes: flag = 1, index = 0.
        let done = coll.test_any_with(
            TEST_UNDEFINED,
            null_req,
            |count, reqs, index, flag, status| {
                assert_eq!(count, 1);
                unsafe {
                    *reqs = null_req;
                    *flag = 1;
                    *index = 0;
                    *status = fake_status(3, 55);
                }
                0
            },
        );
        let (idx, st, val) = done.expect("request 0 should complete");
        assert_eq!((idx, st.source_rank(), st.tag(), *val), (0, 3, 55, 99));
        assert_eq!(coll.incomplete(), 0);

        // Exhausted collection: flag = 1, index = MPI_UNDEFINED.
        let after = coll.test_any_with(
            TEST_UNDEFINED,
            null_req,
            |count, reqs, index, flag, status| {
                assert!(all_null(count, reqs, null_req));
                unsafe {
                    *flag = 1;
                    *index = TEST_UNDEFINED;
                    *status = fake_status(-1, -1);
                }
                0
            },
        );
        assert!(after.is_none());
    }

    #[test]
    fn wait_some_clears_result_and_handles_mpi_undefined() {
        let null_req = fake_request(0);
        let (sentinel, d0, d1) = (0i32, 100i32, 200i32);

        // Empty collection: clears existing result and returns empty on MPI_UNDEFINED.
        let mut empty = RequestCollection::<i32>::new(0);
        let mut done = vec![(0, Status::from_raw(fake_status(0, 0)), &sentinel)];
        empty.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, _, outcount, _, _| {
                assert_eq!(incount, 0);
                unsafe {
                    *outcount = TEST_UNDEFINED;
                }
                0
            },
        );
        assert!(done.is_empty());

        // Two requests: complete out of order, then call again while `done` is still non-empty.
        let mut coll = RequestCollection::<i32>::new(2);
        assert_eq!(push_mock(&mut coll, fake_request(1), &d0), 0);
        assert_eq!(push_mock(&mut coll, fake_request(2), &d1), 1);

        coll.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, reqs, outcount, indices, statuses| {
                assert_eq!(incount, 2);
                unsafe {
                    *reqs.add(1) = null_req;
                    *outcount = 1;
                    *indices = 1;
                    *statuses = fake_status(4, 12);
                }
                0
            },
        );
        assert_eq!(done.len(), 1);
        assert_eq!(
            (
                done[0].0,
                done[0].1.source_rank(),
                done[0].1.tag(),
                *done[0].2
            ),
            (1, 4, 12, 200)
        );

        coll.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, reqs, outcount, indices, statuses| {
                assert_eq!(incount, 2);
                unsafe {
                    *reqs = null_req;
                    *outcount = 1;
                    *indices = 0;
                    *statuses = fake_status(5, 11);
                }
                0
            },
        );
        assert_eq!(done.len(), 1);
        assert_eq!(
            (
                done[0].0,
                done[0].1.source_rank(),
                done[0].1.tag(),
                *done[0].2
            ),
            (0, 5, 11, 100)
        );
        assert_eq!(coll.incomplete(), 0);

        // Exhausted collection: `done` is cleared and left empty when MPI returns MPI_UNDEFINED.
        coll.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, reqs, outcount, _, _| {
                assert!(all_null(incount, reqs, null_req));
                unsafe {
                    *outcount = TEST_UNDEFINED;
                }
                0
            },
        );
        assert!(done.is_empty());
    }

    #[test]
    fn test_some_handles_zero_and_mpi_undefined() {
        let null_req = fake_request(0);
        let (d0, d1) = (1i32, 2i32);
        let mut coll = RequestCollection::<i32>::new(2);
        assert_eq!(push_mock(&mut coll, fake_request(1), &d0), 0);
        assert_eq!(push_mock(&mut coll, fake_request(2), &d1), 1);

        // Nothing ready yet: outcount = 0 leaves `done` empty.
        let mut done = vec![(0, Status::from_raw(fake_status(0, 0)), &d0)];
        coll.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, _, outcount, _, _| {
                assert_eq!(incount, 2);
                unsafe {
                    *outcount = 0;
                }
                0
            },
        );
        assert!(done.is_empty());
        assert_eq!(coll.incomplete(), 2);

        // Both complete out of order in one call.
        coll.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, reqs, outcount, indices, statuses| {
                assert_eq!(incount, 2);
                unsafe {
                    *reqs = null_req;
                    *reqs.add(1) = null_req;
                    *outcount = 2;
                    *indices = 1;
                    *indices.add(1) = 0;
                    *statuses = fake_status(0, 22);
                    *statuses.add(1) = fake_status(0, 21);
                }
                0
            },
        );
        assert_eq!(done.len(), 2);
        assert_eq!(
            (
                done[0].0,
                done[0].1.source_rank(),
                done[0].1.tag(),
                *done[0].2
            ),
            (1, 0, 22, 2)
        );
        assert_eq!(
            (
                done[1].0,
                done[1].1.source_rank(),
                done[1].1.tag(),
                *done[1].2
            ),
            (0, 0, 21, 1)
        );
        assert_eq!(coll.incomplete(), 0);

        // Exhausted collection: outcount = MPI_UNDEFINED clears `done` and leaves it empty.
        coll.some_with(
            &mut done,
            TEST_UNDEFINED,
            null_req,
            |incount, reqs, outcount, _, _| {
                assert!(all_null(incount, reqs, null_req));
                unsafe {
                    *outcount = TEST_UNDEFINED;
                }
                0
            },
        );
        assert!(done.is_empty());
    }

    /// `wait_any` must accept requests whose buffer type is unsized, as `Request` does.
    #[test]
    fn wait_any_accepts_unsized_buffers() {
        type WaitAnyFn<'a, D, S> = fn(&mut Vec<Request<'a, D, S>>) -> Option<(usize, Status)>;

        fn signature<'a, D: ?Sized + 'a, S: Scope<'a>>() {
            let _: WaitAnyFn<'a, D, S> = wait_any;
        }
        signature::<[u8], StaticScope>();
        signature::<str, StaticScope>();
    }

    /// Converting a `WaitGuard` back into a `Request` must not leave the guard armed: its
    /// `Drop` waits on the request it holds and panics when the request was moved out.
    #[test]
    fn wait_guard_into_request_does_not_trip_the_guard_drop() {
        static MOCK_DATA: u8 = 0;
        let guard: WaitGuard<'static, u8> =
            unsafe { Request::from_raw(fake_request(1), &MOCK_DATA, StaticScope) }.into();
        let req: Request<'static, u8> = guard.into();
        // `Request::drop` panics by design, so keep the mock handle alive.
        mem::forget(req);
    }
}
