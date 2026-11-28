from vault_librarian.config import Settings
from vault_librarian.doctor import hardware_checks
from vault_librarian.hardware import Gpu, amd_gpus, nvidia_gpus, suggest


def test_nvidia_smi_output_is_parsed():
    out = "NVIDIA GeForce RTX 4070 Ti, 12282, 1452\nbad line\n"
    (gpu,) = nvidia_gpus(run=lambda cmd: out)
    assert gpu.name == "NVIDIA GeForce RTX 4070 Ti"
    assert gpu.total_gb == 12.0 and gpu.free_gb == 10.6


def test_no_nvidia_smi_means_no_gpus():
    assert nvidia_gpus(run=lambda cmd: None) == []


def test_amd_vram_read_from_sysfs(tmp_path):
    dev = tmp_path / "card1" / "device"
    dev.mkdir(parents=True)
    (dev / "mem_info_vram_total").write_text(str(16 * 1024**3))
    (dev / "mem_info_vram_used").write_text(str(2 * 1024**3))
    igpu = tmp_path / "card0" / "device"
    igpu.mkdir(parents=True)
    (igpu / "mem_info_vram_total").write_text(str(512 * 1024**2))  # integrated: skipped
    (gpu,) = amd_gpus(tmp_path)
    assert gpu.total_gb == 16.0 and gpu.free_gb == 14.0


def test_suggestions_by_free_vram():
    assert suggest([Gpu("reference", 12.0, 10.6)]).model == "qwen3:8b"
    assert suggest([Gpu("reference", 12.0, 10.6)]).tested
    assert suggest([Gpu("big", 24.0, 22.0)]).model == "qwen3:14b"
    mid = suggest([Gpu("mid", 8.0, 7.0)])
    assert (mid.model, mid.num_ctx, mid.tested) == ("qwen3:8b", 8192, False)
    assert suggest([Gpu("tiny", 4.0, 3.5)]).model == "qwen3:4b"
    assert suggest([]).model == "qwen3:4b"
    assert suggest([Gpu("no use reported", 16.0)]).model == "qwen3:14b"  # 16 less 2 GB


def test_matching_setup_gets_no_switch_hint():
    s = Settings(ollama_model="qwen3:8b", ollama_num_ctx=16384)
    hw, tip = hardware_checks(s, [Gpu("NVIDIA GeForce RTX 4070 Ti", 12.0, 10.6)], ram=60.0)
    assert "RTX 4070 Ti 12 GB (10.6 GB free); RAM 60 GB" in hw.detail
    assert tip.ok and "ollama pull" not in tip.detail
