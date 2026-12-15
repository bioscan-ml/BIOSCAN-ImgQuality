"""Positive and negative captions for each CLIP audit label."""

LABEL_PROMPTS = {

    "bad_colour_balance": {
        "positive": [
            "unnatural yellow colour cast",
            "faint pastel pink or yellow tint washing over the image",
        ],
        "negative": [
            "white-balanced biological specimen photograph",
            "an insect's natural pigmentation, not incorrect white balance"
        ],
    },

    "corrupted": {
        "positive": [
            "visibly corrupted and unusable biological specimen image with severe digital damage",
            "horizontal scanlines, broken bands, or distorted rows of pixels obscuring the image",
            "partially decoded image with missing, duplicated, or greyed-out regions",
            "biological specimen image with severe block noise or transmission artifacts that destroy image details",
        ],
        "negative": [
            "clear, intact biological specimen photograph",
            "correctly rendered image with continuous details and no digital distortion",
            "image with a global yellow, pink, blue, or green colour cast but no structural damage",
            "bad white balance or colour balance in an otherwise intact image",
            "normal clear petri dish or glass container photographed from above",
            "transparent liquid, circular reflections, glare, bubbles, or bright rings in an intact image",
            "a small biological specimen in an intact low-contrast image",
            "image with natural colour variation, reflections, glare, or low contrast but no corruption",
        ],
    },

    "bad_lighting": {
        "positive": [
            "low light images",
            "Low-contrast images"
        ],
        "negative": [
            "well-exposed photograph",
            "bright, pale, washed-out, or overexposed image",
        ],
    },

    "multi_insect": {
        "positive": [
            "two or more distinct insects visible in the same photograph",
            "multiple separate insect bodies in one image, each with its own head and body",
            "two or more identifiable insect specimens in the same container",
            "a photograph containing several separate insect individuals",
            "an insect and a clearly detached wing, leg, or body fragment in the same image",
        ],
        "negative": [
            "singular object in the image",
            "empty dish with no insect or insect fragment visible"
        ],
    },

    "empty": {
        "positive": [
            "an unoccupied ringed well with only dish reflections visible",
            "an empty circular well",
            "a petri dish containing only its background surface",
            "an unoccupied petri dish",
            "an empty dish showing only the background",
        ],
        "negative": [
            "an insect visible in a petri dish",
            "a tiny pale or translucent insect specimen in a well",
            "a visible insect with a recognizable body, legs, wings, or antennae",
            "a clearly visible detached insect body part or fragment in the dish",
            "a small insect larva or worm-like specimen in a dish"
        ],
    },

    "larvae": {
        "positive": [
            "insect larva that is clearly soft-bodied and worm-like",
            "small worm-like immature insect with no wings or developed legs",
            "immature insect larva whose body is soft and not adult-like",
            "an elongated, segmented, tapered soft-bodied insect larva",
            "a larva with a small head and tiny undeveloped appendages but no functional wings",
        ],
        "negative": [
            "adult insect with legs, antennae, or large compound eyes",
            "detached insect body fragment, leg, or wing",
            "a single detached leg, antenna, hair, or other thin appendage",
        ],
    },

    "frag": {
        "positive": [
            "only part of an insect is visible because the rest extends beyond the edge of the photograph",
            "a severely clipped object with most of the object outside the image",
            "an object photographed too close to the edge so that part of the object is missing from the frame",
        ],
        "negative": [
            "an object fully visible inside the frame and not touching the image boundary",
            "a fully visible object photographed with clear margins on every side",
        ],
    },

    "body_part": {
        "positive": [
            "a detached insect leg photographed by itself",
            "a detached insect wing with no complete insect visible",
            "an isolated insect antenna or appendage with no whole insect present",
            "a separated insect head, thorax, abdomen, leg, or wing",
            "only a detached part of an insect is visible in the dish",
            "an insect appendage lying separately from the rest of the insect",
        ],
        "negative": [
            "a complete intact insect with its head, body, legs, and wings attached",
            "a complete insect with all major body parts connected",
            "an insect specimen whose legs, wings, and antennae are attached to its body",
        ],
    },


    "blurry": {
        "positive": [
            "small blur in image",
            "indistinct blob with no sharp details",
        ],
        "negative": [
            "a sharply focused insect with distinct legs, wings, and body features",
            "a sharp in-focus photograph of an insect with crisp edges",
            "a clear image with well-defined details and no blur"
        ],
    },

    "plant": {
        "positive": ["a plant", "green vegetation", "leaves visible"],
        "negative": ["no plant or vegetation", "an insect with no plant visible"],
    },
}
TEMPLATES = [
    "{}",
    "a photo of {}",
    "a photograph including {}",
    "a petri dish showing {}",
    "a biological specimen image showing {}"
]
