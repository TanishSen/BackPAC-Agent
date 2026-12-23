"""What reaches the voice is only what should be said."""

import pytest

from src.bot.processors.tts_text_sanitize import has_speakable_tts_text, sanitize_tts_text


@pytest.mark.parametrize(
    "written, spoken",
    [
        ("**Rajdhani** leaves at `6`", "Rajdhani leaves at 6"),
        ("<break time='1s'/>Here you go", "Here you go"),
        ("[warmly] Hello", "[warmly] Hello"),
        ("", ""),
    ],
)
def test_markup_is_removed_and_delivery_tags_are_kept(written, spoken):
    assert sanitize_tts_text(written) == spoken


@pytest.mark.parametrize(
    "text, speakable", [("[laughs]", False), ("  ", False), ("[laughs] Yes", True)]
)
def test_a_delivery_tag_alone_is_not_speech(text, speakable):
    assert has_speakable_tts_text(text) is speakable
