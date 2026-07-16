from caster_copilot.api import create_app
from caster_copilot.wiring import build_default_deps

app = create_app(build_default_deps())
