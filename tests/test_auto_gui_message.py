"""The reply once the editor made the screens of the class diagram.

It once counted and named a page per class while the editor chose others: more pages, and none for a class that is
only a part of another. The reply says what the screens do and leaves the pages to the page list.
"""

import re

import pytest

from app.confirmation import _build_auto_gui_message


@pytest.mark.parametrize("offer_generation", [True, False])
def test_the_reply_says_the_screens_are_there_without_counting_or_naming_them(offer_generation):
    message = _build_auto_gui_message(offer_generation)
    assert message.startswith("Your screens are ready")
    assert not re.search(r"\d", message)


def test_generation_is_offered_only_when_the_request_asked_for_the_app():
    assert _build_auto_gui_message(True) != _build_auto_gui_message(False)
