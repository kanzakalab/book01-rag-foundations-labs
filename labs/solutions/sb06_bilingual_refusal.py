"""Chapter 6, exercise 3: refuse in the language of the question."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ch02.normalize import script_of  # noqa: E402
from ch06.rag import REFUSAL  # noqa: E402

# "This was not found in the policies you can see. Please ask the policy owner or your team lead."
REFUSAL_BN = ("আপনি যে নীতিগুলো "
              "দেখতে পারেন তাতে "
              "এটি পাওয়া যায়নি। "
              "নীতির দায়িত্বপ্রাপ্ত "
              "ব্যক্তি বা আপনার "
              "টিম লিডকে জিজ্ঞাসা "
              "করুন।")


def refusal_for(question: str) -> str:
    """Bangla script gets the Bangla text; English and Banglish get English, which Banglish writers read."""
    return REFUSAL_BN if script_of(question) in ("bn", "mixed") else REFUSAL
