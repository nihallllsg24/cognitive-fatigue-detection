from pathlib import Path
import streamlit.components.v1 as components

_component = components.declare_component(
    "browser_fatigue_tracker",
    path=str(Path(__file__).parent / "frontend")
)

def browser_tracker(key=None):
    return _component(key=key, default=None)


_keyboard_component = components.declare_component(
    "browser_keyboard_tracker",
    path=str(Path(__file__).parent / "keyboard")
)

def browser_keyboard(key=None):
    return _keyboard_component(key=key, default=None)
