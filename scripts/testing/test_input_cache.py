"""input_paths local cache: copy rules of _sync and use_local_cache."""
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import input_paths as ip


def _write(p, text, mtime=None):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w") as f:
        f.write(text)
    if mtime is not None:
        os.utime(p, (mtime, mtime))


def _read(p):
    with open(p) as f:
        return f.read()


def test_sync_dir_copies_skips_and_deletes():
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "src"), os.path.join(t, "dst")
        _write(os.path.join(src, "m1", "metadata.pkl"), "a")
        _write(os.path.join(src, "m2", "metadata.pkl"), "b")
        assert ip._sync(src, dst, force=False) == 2
        assert ip._sync(src, dst, force=False) == 0
        assert ip._sync(src, dst, force=True) == 2
        # removed model folder disappears from the cache
        os.remove(os.path.join(src, "m2", "metadata.pkl"))
        os.rmdir(os.path.join(src, "m2"))
        ip._sync(src, dst, force=False)
        assert not os.path.exists(os.path.join(dst, "m2"))


def test_same_size_new_mtime_is_copied():
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "a.h5"), os.path.join(t, "c", "a.h5")
        _write(src, "old", mtime=1_000_000)
        ip._sync(src, dst, force=False)
        _write(src, "new", mtime=2_000_000)
        assert ip._sync(src, dst, force=False) == 1
        assert _read(dst) == "new"


def test_force_copies_same_size_and_mtime():
    with tempfile.TemporaryDirectory() as t:
        src, dst = os.path.join(t, "s", "x.json"), os.path.join(t, "d", "x.json")
        _write(src, "v1", mtime=1_000_000)
        ip._sync(os.path.dirname(src), os.path.dirname(dst), force=False)
        _write(src, "v2", mtime=1_000_000)
        assert ip._sync(os.path.dirname(src), os.path.dirname(dst), force=False) == 0
        assert ip._sync(os.path.dirname(src), os.path.dirname(dst), force=True) == 1
        assert _read(dst) == "v2"


def test_use_local_cache_repoints_network_paths_only():
    with tempfile.TemporaryDirectory() as t:
        net = os.path.join(t, "net")
        saved = {k: getattr(ip, k) for k in ("NETWORK_ROOT", "LOCAL_CACHE") + ip.CACHED_INPUTS}
        try:
            ip.NETWORK_ROOT, ip.LOCAL_CACHE = net, os.path.join(t, "cache")
            ip.BASE_HDF = os.path.join(net, "main.h5")
            ip.REPM_MODEL_DIR = os.path.join(net, "repm")
            ip.ACCESS_INDICATORS_H5 = os.path.join(t, "local", "access.h5")
            ip.NETWORKS_2050_H5 = os.path.join(net, "nets.h5")
            _write(ip.BASE_HDF, "h")
            _write(os.path.join(ip.REPM_MODEL_DIR, "m", "metadata.pkl"), "m")
            _write(ip.ACCESS_INDICATORS_H5, "a")
            _write(ip.NETWORKS_2050_H5, "n")
            local_access = ip.ACCESS_INDICATORS_H5
            ip.use_local_cache()
            assert ip.BASE_HDF.startswith(ip.LOCAL_CACHE) and _read(ip.BASE_HDF) == "h"
            assert _read(os.path.join(ip.REPM_MODEL_DIR, "m", "metadata.pkl")) == "m"
            assert ip.ACCESS_INDICATORS_H5 == local_access
            # unreadable source is an error, not a silent fallback to the cache
            ip.BASE_HDF = os.path.join(net, "missing.h5")
            try:
                ip.use_local_cache()
                raise AssertionError("expected FileNotFoundError")
            except FileNotFoundError:
                pass
        finally:
            for k, v in saved.items():
                setattr(ip, k, v)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
