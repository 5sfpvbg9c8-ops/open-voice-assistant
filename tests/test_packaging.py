from voice_layer import _build_backend


def test_metadata_declares_audio_extra_without_base_dependency():
    metadata = _build_backend._metadata()
    assert "Provides-Extra: audio\n" in metadata
    assert "Requires-Dist: sounddevice>=0.4; extra == 'audio'\n" in metadata
