"""Feedback Lens: customer feedback intelligence with an LLM batch pipeline and a cited Q&A agent.

Course concepts are tagged with `📚 COURSE:` comments:
    grep -rn "COURSE:" src app.py evals tests --include=*.py
"""

import warnings

__version__ = "1.0.0"
warnings.filterwarnings("ignore", message="Pydantic serializer warnings", category=UserWarning)
