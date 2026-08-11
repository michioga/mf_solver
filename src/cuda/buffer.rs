use std::ffi::c_void;
use std::marker::PhantomData;

const MEMCPY_HOST_TO_DEVICE: i32 = 1;
const MEMCPY_DEVICE_TO_HOST: i32 = 2;

unsafe extern "C" {
    fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
    fn cudaFree(dev_ptr: *mut c_void) -> i32;
    fn cudaMemset(dev_ptr: *mut c_void, value: i32, count: usize) -> i32;
    fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
}

/// GPU上のメモリを安全に管理するラッパー構造体
pub struct CudaBuffer<T> {
    ptr: *mut c_void,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> CudaBuffer<T> {
    /// ゼロ初期化されたGPUメモリを確保する
    pub fn new(len: usize) -> Self {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let bytes = len * std::mem::size_of::<T>();
        unsafe {
            let status = cudaMalloc(&mut ptr, bytes);
            if status != 0 {
                panic!("cudaMalloc に失敗しました (Error Code: {})", status);
            }
            cudaMemset(ptr, 0, bytes);
        }
        Self {
            ptr,
            len,
            _marker: PhantomData,
        }
    }
    /// バッファの内容をゼロクリアする
    pub fn zero(&self) {
        let bytes = self.len * std::mem::size_of::<T>();
        unsafe {
            cudaMemset(self.ptr, 0, bytes);
        }
    }
    /// ホスト(CPU)側のスライスからデータをGPUへコピーしてバッファを作成
    pub fn from_slice(data: &[T]) -> Self {
        let buffer = Self::new(data.len());
        let bytes = data.len() * std::mem::size_of::<T>();
        unsafe {
            let status = cudaMemcpy(
                buffer.ptr,
                data.as_ptr() as *const c_void,
                bytes,
                MEMCPY_HOST_TO_DEVICE,
            );
            if status != 0 {
                panic!("cudaMemcpy (Host -> Device) に失敗しました");
            }
        }
        buffer
    }

    /// GPUからホスト(CPU)側へデータをコピーしてVecとして取得
    pub fn to_vec(&self) -> Vec<T>
    where
        T: Default + Clone,
    {
        let mut vec = vec![T::default(); self.len];
        let bytes = self.len * std::mem::size_of::<T>();
        unsafe {
            let status = cudaMemcpy(
                vec.as_mut_ptr() as *mut c_void,
                self.ptr,
                bytes,
                MEMCPY_DEVICE_TO_HOST,
            );
            if status != 0 {
                panic!("cudaMemcpy (Device -> Host) に失敗しました");
            }
        }
        vec
    }

    /// GPUの生ポインタを取得 (C FFI に渡す用)
    pub fn as_ptr(&self) -> *const T {
        self.ptr as *const T
    }

    pub fn as_mut_ptr(&self) -> *mut T {
        self.ptr as *mut T
    }

    /// 要素数を取得
    pub fn len(&self) -> usize {
        self.len
    }
}

/// スコープを抜けた際に自動でGPUメモリを解放
impl<T> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                cudaFree(self.ptr);
            }
        }
    }
}
