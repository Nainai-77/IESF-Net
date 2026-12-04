"""Export numerical timing, reconstruction, partition and alignment diagnostics as Appendix B.2 CSV/JSON."""
from _common import config_from, parser

from iesf.pipeline import stage_checks

if __name__ == "__main__":
    stage_checks(config_from(parser(__doc__).parse_args()))
