"""Claims in Bangla, and Bangla mixed with English (Day 110, D-101): BPL fans write both.

The model reads; the code checks; the read-back is in English, for the user to confirm.
Before the question reader sees a Bangla claim, its digits become English digits and the
names and words below become their English spellings, so the reader's own checks (every
name and number must be in the words) still hold. The list is hand-made from common
public spellings; the register is still searched in English (L-099).

Whether this is switched on is decided by a rule written first (D-101), on 20 made-up
practice claims (thesis/practice/day110_bangla_claims.txt), never on CricClaims: off until
then, a Bangla claim is refused with that reason.
"""

BANGLA_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")

# the switch: True only once the rule has passed (D-101)
BANGLA_ON = False

# Bangla words -> the English the readers and the register know
WORDS = {
    # players
    "সাকিব": "Shakib",
    "তামিম": "Tamim",
    "মুশফিকুর": "Mushfiqur",
    "মুশফিক": "Mushfiqur",
    "লিটন": "Liton",
    "মুস্তাফিজ": "Mustafizur",
    "মোস্তাফিজ": "Mustafizur",
    "মাহমুদউল্লাহ": "Mahmudullah",
    "মাশরাফি": "Mashrafe",
    "তাসকিন": "Taskin",
    "মিরাজ": "Mehidy",
    "শান্ত": "Shanto",
    "সৌম্য": "Soumya",
    "মুমিনুল": "Mominul",
    "তাওহীদ হৃদয়": "Towhid Hridoy",
    "রিশাদ": "Rishad",
    "কোহলি": "Kohli",
    "রোহিত": "Rohit",
    "বাবর": "Babar",
    # teams and places
    "বাংলাদেশ": "Bangladesh",
    "ভারত": "India",
    "পাকিস্তান": "Pakistan",
    "শ্রীলঙ্কা": "Sri Lanka",
    "অস্ট্রেলিয়া": "Australia",
    "ইংল্যান্ড": "England",
    "ঢাকা": "Dhaka",
    "চট্টগ্রাম": "Chattogram",
    "সিলেট": "Sylhet",
    "রংপুর": "Rangpur",
    "খুলনা": "Khulna",
    "রাজশাহী": "Rajshahi",
    "বরিশাল": "Barishal",
    "কুমিল্লা": "Cumilla",
    "নোয়াখালী": "Noakhali",
    "মিরপুর": "Mirpur",
    # leagues and formats
    "বিপিএল": "BPL",
    "আইপিএল": "IPL",
    "টি-টোয়েন্টি": "T20",
    "টি২০": "T20",
    "ওয়ানডে": "ODI",
    "টেস্ট": "Test",
    # what is counted
    "স্ট্রাইক রেট": "strike rate",
    "রান": "runs",
    "উইকেট": "wickets",
    "গড়": "average",
    "ইকোনমি": "economy",
    "সর্বোচ্চ": "most",
    "প্রথম": "first",
    "একমাত্র": "only",
    "থেকে": "since",
}


def is_bangla(text: str) -> bool:
    """Any letter of the Bengali script."""
    for char in text:
        if "ঀ" <= char <= "৿":
            return True
    return False


def in_english(text: str) -> str:
    """The claim with Bangla digits and the known words in English; any other word kept,
    so a name the list lacks stays unknown rather than guessed."""
    said = text.translate(BANGLA_DIGITS)
    for word in sorted(WORDS, key=len, reverse=True):  # "মুশফিকুর" before "মুশফিক"
        # a space either side: Bangla glues endings to a name ("কোহলির", Kohli's), and
        # the reader's checks look for whole words
        said = said.replace(word, f" {WORDS[word]} ")
    return " ".join(said.split())
