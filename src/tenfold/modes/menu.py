"""Screens of numbered cards, chosen with fingers or keys: the start menu and its submenus."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from tenfold import config
from tenfold.modes.back import Back
from tenfold.modes.base import ModeRequest, Screen
from tenfold.modes.dwell import Dwell
from tenfold.tracking import HandState
from tenfold.ui import game


@dataclass(frozen=True)
class Card:
    screen: Screen
    title: str
    subtitle: str


# Each menu's title and its cards, in the order of their numbers.
PAGES: dict[Screen, tuple[str, tuple[Card, ...]]] = {
    Screen.MENU: (
        "Tenfold",
        (
            Card(Screen.COUNT, "Count", "Live finger count"),
            Card(Screen.GAMES, "Games", "Play with numbers"),
            Card(Screen.MUSIC, "Music", "Play with your hands"),
        ),
    ),
    Screen.GAMES: (
        "Games",
        (
            Card(Screen.SHOW_ME, "Show me", "Match the number"),
            Card(Screen.MATH, "Math", "Answer with fingers"),
            Card(Screen.RPS, "Rock Paper Scissors", "Beat the computer"),
        ),
    ),
    Screen.MUSIC: (
        "Music",
        (
            Card(Screen.GUITAR, "Guitar", "Strum chords"),
            Card(Screen.UKULELE, "Ukulele", "Four strings"),
            Card(Screen.PIANO, "Finger piano", "Bend to play"),
            Card(Screen.DRUMS, "Air drums", "Hit the pads"),
            Card(Screen.SONGS, "Songs", "Play a tune"),
        ),
    ),
}
_LEADING_TO = {card.screen: (page, card) for page, (_, cards) in PAGES.items() for card in cards}
# macOS draws these effects into the camera picture when it sees some hand gestures.
MAC_TIP = "Seeing balloons or fireworks? Turn off Reactions in the menu bar's camera menu."


def title(screen: Screen) -> str:
    """The name on the card that leads to `screen`."""
    return _LEADING_TO[screen][1].title


def parent(request: ModeRequest) -> ModeRequest | None:
    """The screen one level up, or None from the start menu."""
    if request.mode is Screen.MATH and "level" in request.options:
        return ModeRequest(Screen.MATH)  # from a quiz to the choice of level
    if request.mode not in _LEADING_TO:
        return None
    return ModeRequest(_LEADING_TO[request.mode][0])


class CardMenu:
    """Choosing card 1, 2 and so on asks for the first, second and so on of `requests`."""

    def __init__(
        self,
        total: int | None,
        requests: Sequence[ModeRequest],
        *,
        seconds: float,
        back: Back | None = None,
    ) -> None:
        """`total` is what is held up as the screen opens, so that it does not choose at once."""
        self._requests = dict(enumerate(requests, start=1))
        self._dwell = Dwell(seconds, self._requests, blocked=total)
        self._back = back

    def update(self, state: HandState, now: float) -> ModeRequest | None:
        total = state.total
        if self._back is not None:
            if (request := self._back.update(state, now)) is not None:
                return request
            if self._back.touched:
                total = None  # the fingers of a hand resting on Back choose no card
        chosen = self._dwell.update(total, now)
        return None if chosen is None else self._requests[chosen]

    def key(self, key: str, now: float) -> ModeRequest | None:
        return {str(number): request for number, request in self._requests.items()}.get(key)

    def draw_back(self, canvas: np.ndarray) -> None:
        if self._back is not None:
            self._back.draw(canvas)


class Menu(CardMenu):
    def __init__(
        self,
        total: int | None,
        *,
        page: Screen = Screen.MENU,
        tip: str = "",
        back: Back | None = None,
    ) -> None:
        self._title, cards = PAGES[page]
        self._cards = [(card.title, card.subtitle) for card in cards]
        requests = [ModeRequest(card.screen) for card in cards]
        super().__init__(total, requests, seconds=config.MENU_DWELL_S, back=back)
        self._tip = tip

    def draw(self, canvas: np.ndarray, state: HandState, now: float) -> None:
        hints = ("Q quit",) if self._back is None else ("M menu", "Esc back", "Q quit")
        game.menu(
            canvas,
            self._cards,
            self._dwell.held,
            self._dwell.progress,
            self._tip,
            title=self._title,
            hints=hints,
        )
        self.draw_back(canvas)
