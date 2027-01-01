#![cfg(feature = "wgpu")]
use tf_core::{gpu_adapters, Device, GpuSession, Result, Tensor};

#[test]
fn resident_storage_and_session_boundaries() -> Result<()> {
    let adapters = gpu_adapters();
    if adapters.is_empty() {
        assert!(std::env::var_os("TF_REQUIRE_WGPU").is_none());
        return Ok(());
    }
    let session = GpuSession::new(Device::Gpu(0))?;
    let source = Tensor::from_vec(vec![1., 2., 3., 4., 5., 6.], [2, 3])?.transpose_axes(0, 1)?;
    let t = session.upload(&source)?;
    assert_eq!(t.dims(), [3, 2]);
    assert_eq!(t.device(), Device::Gpu(0));
    let alias = t.clone();
    assert_eq!(alias.id(), t.id());
    let z = t.add(&alias)?.relu()?;
    session.synchronize()?;
    let stats = session.stats();
    assert_eq!(
        (
            stats.uploads,
            stats.upload_bytes,
            stats.readbacks,
            stats.dispatches
        ),
        (1, 24, 0, 2)
    );
    assert_eq!(z.download()?.to_vec()?, [2., 8., 4., 10., 6., 12.]);
    assert_eq!(t.download()?.to_vec()?, source.to_vec()?);
    assert_eq!(session.stats().read_bytes, 48);
    assert!(session.upload(&Tensor::zeros([0, 2])).is_err());
    assert!(session.upload(&source.cast(tf_core::DType::F64)).is_err());
    assert!(GpuSession::new(Device::Cpu).is_err());
    let foreign = GpuSession::new(Device::Gpu(0))?.upload(&source)?;
    assert!(t.mul(&foreign).is_err());
    assert!(t.matmul(&t).is_err());
    assert!(t.add(&session.zeros([2, 3])?).is_err());
    assert!(session.zeros([usize::MAX, 2]).is_err());
    Ok(())
}
