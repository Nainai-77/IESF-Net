"""Export attention, routing, contrasts, exact origin-date ranges and learned category half-lives (CSV/JSON)."""
from _common import config_from, parser

from iesf.pipeline import stage_interpret

if __name__ == "__main__":
    a = parser(__doc__).parse_args()
    stage_interpret(config_from(a), a.markets)
