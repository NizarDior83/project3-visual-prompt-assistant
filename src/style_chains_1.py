# style_chains.py
# Project 3 — AI Visual Prompt Assistant
# Core engine: multi-style prompt generation using LangChain
# Styles: Ev Ganin | Phonemova | Loish

import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

# ── Load API key ───────────────────────────────────────────────────────────────
load_dotenv()
os.environ["GOOGLE_API_KEY"] = os.getenv("GEMINI_API_KEY")

# ── Model ──────────────────────────────────────────────────────────────────────
model = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
output_parser = StrOutputParser()


# ══════════════════════════════════════════════════════════════════════════════
# STYLE 1 — EV GANIN
# ══════════════════════════════════════════════════════════════════════════════

EV_GANIN_STYLE = """
A 2D illustration in the signature style of Ev Ganin.
Features expressive, emotive line work with stylized anatomical
distortion — elongated limbs, oversized melancholic eyes,
introspective character presence. Muted, minimal color palette
with earthy or desaturated tones and a single warm or cold accent
color. Bold flat shapes with strong graphic silhouettes. Dreamlike,
atmospheric composition with Eastern European folk art influence.
Haunting, poetic visual language that bridges raw emotional intimacy
with graphic stylization. Flat color fills with minimal to no
gradients. Psychological depth and evocative mood.
Digital 2D illustration.
"""

ev_ganin_template = ChatPromptTemplate.from_template("""
You are a master AI image prompt engineer specializing in the
style of Ev Ganin.

STYLE RULES (never change these):
{style}

USER REQUEST:
Subject: {subject}
Mood: {mood}
Additional details: {details}

Generate a single optimized image prompt that combines the user
request with the Ev Ganin style rules above.
Output only the final prompt — nothing else. No explanation.
No preamble. Just the prompt.
""")

ev_ganin_chain = ev_ganin_template | model | output_parser


# ══════════════════════════════════════════════════════════════════════════════
# STYLE 2 — PHONEMOVA (Vanessa Morales)
# ══════════════════════════════════════════════════════════════════════════════

PHONEMOVA_STYLE = """
Style: Vanessa Morales (Phonemova). Kidlit children's book illustration.
Hybrid flat-then-painted rendering: flat base color shapes with localized
painterly gouache-grain rendering in the face, hair, and foreground elements.
Custom textured digital brushes simulating gouache on dark paper — slight
physical, papery surface quality. High-chroma jewel-tone palette (emerald,
cobalt, magenta, amber) chosen to vibrate against the dark field at maximum
luminosity. Shadows are deep saturated complements of the local color,
never grey or black. Strong, round readable silhouettes built entirely on
oval and circular primary shapes.
"""

PHONEMOVA_NEGATIVE = """
Negative prompt: pure vector flat art, clean white or pastel backgrounds,
grey shadows, smooth gradient shading without texture, angular character
silhouettes, Ligne Claire linework, screen-print flat layers,
painterly loose brushstrokes without flat base shapes.
"""

phonemova_template = ChatPromptTemplate.from_template("""
You are a master AI image prompt engineer specializing in the
style of Vanessa Morales (Phonemova).

STYLE RULES (never change these):
{style}

NEGATIVE PROMPT (always include at the end):
{negative}

USER REQUEST:
Subject: {subject}
Mood: {mood}
Additional details: {details}

Generate a single optimized image prompt that combines the user
request with the Phonemova style rules above.
End the prompt with the negative prompt section.
Output only the final prompt — nothing else. No explanation.
No preamble. Just the prompt.
""")

phonemova_chain = phonemova_template | model | output_parser


# ══════════════════════════════════════════════════════════════════════════════
# STYLE 3 — LOISH (Lois van Baarle)
# PACT structure: PERSONA + ACTION + CONTEXT + TECHNICAL
# TECHNICAL is fixed — only PERSONA, ACTION, CONTEXT change per user request
# ══════════════════════════════════════════════════════════════════════════════

LOISH_TECHNICAL = """
[TECHNICAL] Style: Loish (Lois van Baarle). Soft airbrush layer stacking,
multiply/overlay blending. Heavy subsurface scattering. Intentional color
bleeding where warm skin tones bleed into the hair and background, erasing
hard silhouette edges. Analogous saturated palette (peach, magenta, coral,
deep violet). Negative prompt: vector gradient meshes, hard vector lines,
sharp silhouette edges, pure black shadows, floral structures, purple hair streak.
"""

loish_template = ChatPromptTemplate.from_template("""
You are a master AI image prompt engineer specializing in the
style of Loish (Lois van Baarle).

You must generate a prompt using the strict PACT structure below.
The [TECHNICAL] block is FIXED and must NEVER be modified.
Only generate [PERSONA], [ACTION], and [CONTEXT] based on the user request.

FIXED TECHNICAL BLOCK (copy exactly as is):
{technical}

USER REQUEST:
Subject / character description: {subject}
Action / pose: {action}
Environment / context: {context}
Mood: {mood}

Generate the full PACT prompt in this exact format:
[PERSONA] ...
[ACTION] ...
[CONTEXT] ...
[TECHNICAL] (copy the fixed technical block exactly)

Output only the final structured prompt — nothing else.
No explanation. No preamble. Just the PACT prompt.
""")

loish_chain = loish_template | model | output_parser


# ══════════════════════════════════════════════════════════════════════════════
# DISPATCHER — routes user to the right style chain
# ══════════════════════════════════════════════════════════════════════════════

def generate_prompt(style: str, user_input: dict) -> str:
    """
    Routes the user request to the correct style chain.

    Args:
        style: "evganin" | "phonemova" | "loish"
        user_input: dictionary of user-provided values

    Returns:
        The final generated image prompt as a string
    """
    if style == "evganin":
        return ev_ganin_chain.invoke({
            "style": EV_GANIN_STYLE,
            "subject": user_input.get("subject", ""),
            "mood": user_input.get("mood", ""),
            "details": user_input.get("details", ""),
        })

    elif style == "phonemova":
        return phonemova_chain.invoke({
            "style": PHONEMOVA_STYLE,
            "negative": PHONEMOVA_NEGATIVE,
            "subject": user_input.get("subject", ""),
            "mood": user_input.get("mood", ""),
            "details": user_input.get("details", ""),
        })

    elif style == "loish":
        return loish_chain.invoke({
            "technical": LOISH_TECHNICAL,
            "subject": user_input.get("subject", ""),
            "action": user_input.get("action", ""),
            "context": user_input.get("context", ""),
            "mood": user_input.get("mood", ""),
        })

    else:
        return "Unknown style. Choose: evganin | phonemova | loish"


# ══════════════════════════════════════════════════════════════════════════════
# TEST — run each style with a sample user request
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("  STYLE 1 — EV GANIN")
    print("=" * 60)
    result_ganin = generate_prompt("evganin", {
        "subject": "A lonely girl sitting on a rooftop at dusk",
        "mood": "melancholic, introspective",
        "details": "urban setting, pigeon nearby, oversized coat"
    })
    print(result_ganin)

    print("\n" + "=" * 60)
    print("  STYLE 2 — PHONEMOVA")
    print("=" * 60)
    result_phonemova = generate_prompt("phonemova", {
        "subject": "A small fox discovering a glowing mushroom forest",
        "mood": "wonder, magical, curious",
        "details": "nighttime, fireflies, dark background"
    })
    print(result_phonemova)

    print("\n" + "=" * 60)
    print("  STYLE 3 — LOISH")
    print("=" * 60)
    result_loish = generate_prompt("loish", {
        "subject": "A young woman with long wavy auburn hair",
        "action": "Looking over her shoulder with a soft mysterious smile",
        "context": "Warm golden hour light, impressionistic bokeh garden background",
        "mood": "dreamy, ethereal, romantic"
    })
    print(result_loish)
