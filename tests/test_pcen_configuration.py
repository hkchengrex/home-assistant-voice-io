import numpy as np
import pytest

from ha_voice.audio import Audio, load_wav, save_wav, trim_silence
from ha_voice.config import RecognizerConfig, load_config
from ha_voice.features import extract_command_features
from ha_voice.matcher import load_templates


@pytest.mark.parametrize('field,value', [('pcen_smoothing', 0), ('pcen_smoothing', 2),
                                       ('pcen_alpha', -1), ('pcen_alpha', 2),
                                       ('pcen_high_order_weight', -1),
                                       ('pcen_high_order_weight', 1.1)])
def test_invalid_config(tmp_path, field, value):
    path = tmp_path / 'commands.toml'
    path.write_text(f'[recognizer]\n{field} = {value}\n')
    with pytest.raises(ValueError, match=field):
        load_config(path)


def test_response_check_pitch_limit(tmp_path):
    base = '[commands.example]\ndescription = "Example"\n'
    path = tmp_path / 'commands.toml'
    path.write_text(base)
    assert load_config(path).response_check.pitch_limit_hz is None
    path.write_text(base + '[response_check]\npitch_limit_hz = 460\n')
    assert load_config(path).response_check.pitch_limit_hz == 460.0
    for value in ('0', '-5', '"high"', 'true'):
        path.write_text(base + f'[response_check]\npitch_limit_hz = {value}\n')
        with pytest.raises(ValueError, match='pitch_limit_hz'):
            load_config(path)


@pytest.mark.parametrize("weight", [1.0, 0.5])
def test_configured_templates_match_query_features(tmp_path, weight):
    options = RecognizerConfig(
        pcen_smoothing=.1, pcen_alpha=.95, pcen_high_order_weight=weight
    ).pcen_options
    samples = np.random.default_rng(3).normal(0, .1, 8000).astype(np.float32)
    for label in ('example', '_not_command'):
        path = tmp_path / label / 'sample.wav'
        path.parent.mkdir()
        save_wav(path, Audio(samples, 16000))
    templates = load_templates(tmp_path, **options)
    assert len(templates) == 2
    for template in templates:
        audio = load_wav(template.path)
        trimmed = trim_silence(audio.samples, audio.sample_rate)
        np.testing.assert_array_equal(template.features, extract_command_features(trimmed, **options))
        assert not np.array_equal(template.features, extract_command_features(trimmed))


def test_high_order_weight_tapers_cepstra_and_deltas(tmp_path):
    path = tmp_path / "commands.toml"
    path.write_text("[recognizer]\npcen_high_order_weight = 0.5\n[commands.example]\n")
    options = load_config(path).recognizer.pcen_options
    samples = np.random.default_rng(1).normal(0, .1, 8000).astype(np.float32)
    original = extract_command_features(samples)
    weighted = extract_command_features(samples, **options)
    weights = np.linspace(1, .5, 13)
    weights /= np.sqrt(np.mean(weights ** 2))
    np.testing.assert_allclose(weighted, original * np.tile(weights, 2), atol=1e-6)
    np.testing.assert_array_equal(original, extract_command_features(samples, high_order_weight=1))
    with pytest.raises(ValueError, match="high_order_weight"):
        extract_command_features(samples, high_order_weight=np.nan)
