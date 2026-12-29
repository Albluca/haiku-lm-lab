"""100-theme semantic ontology, bi-encoder multi-theme tagger, corpus-IDF
keyword extractor, and topic-adherence scorer for `haiku-lm-lab`.

Why bi-encoder semantic tagging (`BAAI/bge-base-en-v1.5`)?
    Around 85% of our pretraining corpus (`taucris/haiku_333K`) lacks topic
    metadata. Picking literal longest words from the poem creates a lexical
    copy-shortcut instead of true thematic conditioning. Running a 4B
    generative LLM across 371k haikus would burn ~6-40 Colab CU, whereas a
    109M bi-encoder (`BAAI/bge-base-en-v1.5`) encodes all 371k short poems
    against 100 curated theme anchors in ~3-4 minutes (~0.5 CU) on an L4 GPU.

CPU-safety & determinism:
    When no GPU (or `sentence-transformers`) is present, `mode="auto"` falls
    back cleanly to a deterministic lexical taxonomy + corpus-IDF tagger so
    local unit tests and CPU-only runs never download model weights.
"""

from __future__ import annotations

import importlib.util
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"

_WORD_RE = re.compile(r"[A-Za-z]{2,}")
_CONTENT_WORD_RE = re.compile(r"[A-Za-z]{3,}")

# Keep stopword set self-contained to avoid circular imports with `data.py`.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
        "her", "was", "one", "our", "out", "has", "have", "his", "how", "its",
        "may", "new", "now", "old", "see", "two", "way", "who", "did", "get",
        "got", "let", "put", "say", "she", "too", "use", "with", "from", "that",
        "this", "they", "them", "then", "than", "when", "what", "will", "into",
        "your", "more", "some", "such", "only", "over", "also", "back", "been",
        "come", "could", "does", "down", "each", "even", "find", "give", "good",
        "here", "just", "keep", "know", "like", "long", "look", "made", "make",
        "many", "most", "much", "must", "near", "need", "never", "next", "once",
        "other", "part", "same", "should", "still", "take", "tell", "their",
        "there", "these", "thing", "think", "those", "though", "through", "under",
        "until", "upon", "very", "want", "well", "were", "where", "which",
        "while", "would", "after", "again", "against", "about", "above", "across",
        "along", "always", "among", "another", "around", "because", "before",
        "behind", "below", "between", "both", "during", "every", "myself",
        "yourself", "himself", "herself", "itself", "ours", "shall", "cannot",
        "dont", "cant", "wont", "isnt", "arent", "wasnt", "werent", "havent",
        "hasnt", "hadnt", "didnt", "doesnt", "wouldnt", "couldnt", "shouldnt",
        "thats", "theres", "heres", "whats", "whos", "write", "compose",
        "create", "craft", "generate", "poem", "haiku", "three", "line", "lines",
        "syllable", "syllables", "inspired", "capturing", "describing",
        "focusing", "strict", "reply", "output", "please", "using", "based",
        "theme", "topic",
    }
)


@dataclass(frozen=True)
class ThemeSpec:
    """One curated theme in the 10-pillar × 10-theme haiku ontology."""

    name: str
    pillar: str
    anchor_text: str
    rationale: str
    keywords: tuple[str, ...]


THEME_PILLARS: tuple[str, ...] = (
    "Seasons & Weather",
    "Landscapes & Water",
    "Flora & Botanical Life",
    "Fauna & Creatures",
    "Sky, Light & Cosmos",
    "Emotions & Inner Life",
    "Relationships & Humanity",
    "Daily Life, Food & Home",
    "City, Work & Technology",
    "Time, Art, Myth & Reflection",
)

# Balanced 50/50 ontology: Pillars 1-5 cover classical haiku kigo & nature;
# Pillars 6-10 cover human, emotional, urban, modern, and reflective themes.
THEME_TAXONOMY: tuple[ThemeSpec, ...] = (
    # --- Pillar 1: Seasons & Weather ---
    ThemeSpec(
        name="spring",
        pillar="Seasons & Weather",
        anchor_text="A poem about spring season, thawing snow, fresh green buds, renewal, and mild April breeze.",
        rationale="Core haiku seasonal anchor (kigo) for rebirth, thawing, and fresh growth.",
        keywords=("spring", "april", "march", "may", "thaw", "bloom", "blossom", "bud", "sprout", "vernal", "pollen", "robin"),
    ),
    ThemeSpec(
        name="summer",
        pillar="Seasons & Weather",
        anchor_text="A poem about hot summer days, long daylight, humid air, cicadas, shade, and bright July warmth.",
        rationale="Captures heat, long daylight, cicadas, and vibrant high-season imagery.",
        keywords=("summer", "july", "august", "june", "heat", "humid", "swelter", "sunburn", "solstice", "heatwave", "balmy"),
    ),
    ThemeSpec(
        name="autumn",
        pillar="Seasons & Weather",
        anchor_text="A poem about autumn and fall season, crisp October air, harvest moon, amber tones, and cooling days.",
        rationale="One of the highest-frequency haiku seasons (harvest, crisp air, change).",
        keywords=("autumn", "fall", "october", "september", "november", "harvest", "crisp", "amber", "equinox", "chilly", "cider"),
    ),
    ThemeSpec(
        name="winter",
        pillar="Seasons & Weather",
        anchor_text="A poem about cold winter season, freezing winds, bare branches, short gray days, and stark stillness.",
        rationale="Essential seasonal anchor for cold, stillness, and stark minimal imagery.",
        keywords=("winter", "january", "february", "december", "cold", "freeze", "frozen", "frigid", "chill", "shiver", "hearth", "bare"),
    ),
    ThemeSpec(
        name="rain",
        pillar="Seasons & Weather",
        anchor_text="A poem about rainfall, raindrops tapping roofs and glass, drizzle, puddles, wet streets, and umbrellas.",
        rationale="Ubiquitous poetic motif bridging weather, sound, and mood across both corpora.",
        keywords=("rain", "raindrop", "rainfall", "drizzle", "shower", "downpour", "puddle", "umbrella", "wet", "drip", "monsoon", "patter"),
    ),
    ThemeSpec(
        name="snow & frost",
        pillar="Seasons & Weather",
        anchor_text="A poem about falling snowflakes, white frost on windowpanes, icicles, blizzards, and frozen ground.",
        rationale="Distinguishes frozen precipitation/ice imagery from general winter mood.",
        keywords=("snow", "snowflake", "frost", "ice", "icicle", "blizzard", "sleet", "flurry", "drift", "glacier", "rime", "hail"),
    ),
    ThemeSpec(
        name="wind",
        pillar="Seasons & Weather",
        anchor_text="A poem about blowing wind, gentle breeze, rushing gusts, gale force, and invisible movement across air.",
        rationale="Captures motion, breeze, gusts, and invisible force acting on nature.",
        keywords=("wind", "breeze", "gust", "gale", "zephyr", "blow", "blowing", "whistle", "draft", "windy", "sweep", "howl"),
    ),
    ThemeSpec(
        name="storms & thunder",
        pillar="Seasons & Weather",
        anchor_text="A poem about thunderstorms, flashing lightning, rumbling thunder, dark squalls, and fierce tempests.",
        rationale="High-energy weather contrast (lightning, tempests) distinct from gentle rain.",
        keywords=("storm", "thunder", "lightning", "tempest", "hurricane", "tornado", "squall", "cyclone", "rumble", "flash", "boom"),
    ),
    ThemeSpec(
        name="fog & mist",
        pillar="Seasons & Weather",
        anchor_text="A poem about thick fog, morning mist, drifting haze, veiled horizons, and soft blurred silhouettes.",
        rationale="Classic atmospheric haiku imagery expressing mystery, haze, and soft edges.",
        keywords=("fog", "foggy", "mist", "misty", "haze", "hazy", "vapor", "shroud", "veil", "murk", "steam", "smog"),
    ),
    ThemeSpec(
        name="sunshine & warmth",
        pillar="Seasons & Weather",
        anchor_text="A poem about bright sunshine, warm golden sunbeams, midday glow, sunlit warmth, and clear blue skies.",
        rationale="Captures bright sunbeams, midday heat, and golden light across seasons.",
        keywords=("sun", "sunshine", "sunlight", "sunbeam", "warm", "warmth", "golden", "glow", "radiant", "bask", "noon", "bright"),
    ),
    # --- Pillar 2: Landscapes & Water ---
    ThemeSpec(
        name="ocean & waves",
        pillar="Landscapes & Water",
        anchor_text="A poem about the vast ocean, rolling waves, salt sea spray, crashing surf, and rising tides.",
        rationale="Major coastal/marine motif (tides, surf, salt air) common in prompts and corpora.",
        keywords=("ocean", "sea", "wave", "tide", "surf", "salt", "foam", "swell", "abyss", "marine", "brine", "billow"),
    ),
    ThemeSpec(
        name="rivers & streams",
        pillar="Landscapes & Water",
        anchor_text="A poem about flowing rivers, babbling brooks, mountain streams, rushing currents, and smooth pebbles.",
        rationale="Flowing-water imagery symbolizing movement, current, and continuity.",
        keywords=("river", "stream", "brook", "creek", "current", "flow", "bank", "rapids", "tributary", "babble", "downstream"),
    ),
    ThemeSpec(
        name="lakes & ponds",
        pillar="Landscapes & Water",
        anchor_text="A poem about calm lakes, quiet garden ponds, glassy still water, ripples, and mirrored reflections.",
        rationale="Still-water reflections (the canonical Bashō frog-pond haiku setting).",
        keywords=("lake", "pond", "pool", "ripple", "lagoon", "mirror", "still", "basin", "reflection", "lilypad", "marsh", "marshy"),
    ),
    ThemeSpec(
        name="mountains",
        pillar="Landscapes & Water",
        anchor_text="A poem about towering mountains, snowy peaks, steep ridges, deep valleys, cliffs, and high alpine air.",
        rationale="Iconic vertical landscape motif (peaks, ridges, valleys, elevation).",
        keywords=("mountain", "peak", "summit", "ridge", "valley", "alpine", "cliff", "slope", "canyon", "volcano", "crag", "climb"),
    ),
    ThemeSpec(
        name="forests & woods",
        pillar="Landscapes & Water",
        anchor_text="A poem about deep forests, quiet woods, shaded canopy trails, woodland silence, and towering timber.",
        rationale="Deep woodland settings (trails, canopy, shade) distinct from single trees.",
        keywords=("forest", "woods", "woodland", "jungle", "grove", "canopy", "trail", "glade", "thicket", "wilderness", "underbrush"),
    ),
    ThemeSpec(
        name="deserts",
        pillar="Landscapes & Water",
        anchor_text="A poem about arid deserts, shifting sand dunes, dry cactus heat, oasis stillness, and vast silence.",
        rationale="Arid landscapes (sand, dunes, vast silence) present in modern prompt sets.",
        keywords=("desert", "sand", "dune", "arid", "cactus", "oasis", "mirage", "barren", "dust", "dry", "sahara", "mesa"),
    ),
    ThemeSpec(
        name="fields & meadows",
        pillar="Landscapes & Water",
        anchor_text="A poem about open fields, green meadows, rolling hills, pastures, wheat farmland, and wide horizons.",
        rationale="Open pastoral landscapes (plains, hills, farmland, horizons).",
        keywords=("field", "meadow", "pasture", "prairie", "plain", "hill", "farm", "wheat", "corn", "horizon", "countryside", "barn"),
    ),
    ThemeSpec(
        name="islands & coasts",
        pillar="Landscapes & Water",
        anchor_text="A poem about sandy beaches, rocky shorelines, distant islands, sea cliffs, lighthouses, and harbors.",
        rationale="Shorelines, beaches, cliffs, and lighthouses bridging land and sea.",
        keywords=("island", "coast", "shore", "beach", "bay", "harbor", "lighthouse", "pier", "dock", "shell", "driftwood", "cove"),
    ),
    ThemeSpec(
        name="waterfalls",
        pillar="Landscapes & Water",
        anchor_text="A poem about roaring waterfalls, cascading silver water, plunging spray, and misty rocky pools.",
        rationale="Dynamic cascading water imagery distinct from calm ponds and wide oceans.",
        keywords=("waterfall", "cascade", "falls", "plunge", "cataract", "gush", "spray", "torrent", "chute", "mist"),
    ),
    ThemeSpec(
        name="caves & stone",
        pillar="Landscapes & Water",
        anchor_text="A poem about dark caves, solid stone, smooth river rocks, boulders, pebbles, and ancient earth.",
        rationale="Rocks, boulders, pebbles, and earth textures common in zen/nature haikus.",
        keywords=("cave", "cavern", "stone", "rock", "boulder", "pebble", "granite", "marble", "cliff", "earth", "gravel", "slate"),
    ),
    # --- Pillar 3: Flora & Botanical Life ---
    ThemeSpec(
        name="cherry blossoms",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about delicate pink cherry blossoms, sakura petals drifting in spring wind, and fleeting bloom.",
        rationale="Iconic traditional haiku emblem (sakura) of fleeting beauty and spring.",
        keywords=("cherry", "sakura", "blossom", "pink", "orchard", "hanami", "bough", "petal", "peach"),
    ),
    ThemeSpec(
        name="flowers & petals",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about blooming flowers, soft petals, roses, lilies, lotus blossoms, sunflowers, and sweet scent.",
        rationale="General floral imagery (roses, lilies, lotus, blooming petals) beyond sakura.",
        keywords=("flower", "petal", "rose", "lily", "lotus", "tulip", "daisy", "sunflower", "orchid", "iris", "violet", "bouquet"),
    ),
    ThemeSpec(
        name="trees & branches",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about tall trees, swaying branches, weeping willows, sturdy oaks, maples, bark, and gnarled trunks.",
        rationale="Individual trees (willows, oaks, maples, roots, boughs) as focal subjects.",
        keywords=("tree", "branch", "bough", "trunk", "bark", "willow", "oak", "maple", "birch", "elm", "limb", "shade"),
    ),
    ThemeSpec(
        name="fallen leaves",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about crimson and gold fallen leaves drifting to the ground, dry foliage, and rustling piles.",
        rationale="Specific seasonal imagery of drifting, crimson, and decaying foliage.",
        keywords=("leaf", "leaves", "foliage", "crimson", "rustle", "rake", "wither", "decay", "mulch", "drift", "gold"),
    ),
    ThemeSpec(
        name="grass & moss",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about soft green grass, velvet moss on old stones, ferns, blades sparkling with morning dew.",
        rationale="Ground-level green textures (dew on grass, mossy stones, ferns).",
        keywords=("grass", "moss", "mossy", "fern", "dew", "dewdrop", "blade", "lawn", "turf", "lichen", "reed", "ivy"),
    ),
    ThemeSpec(
        name="gardens",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about tranquil gardens, cultivated flower beds, stone courtyards, zen rock paths, and hedges.",
        rationale="Cultivated nature (courtyards, zen rock gardens, backyard beds, hedges).",
        keywords=("garden", "courtyard", "hedge", "patio", "trellis", "bed", "rake", "bonsai", "greenhouse", "bloom"),
    ),
    ThemeSpec(
        name="bamboo",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about hollow green bamboo stalks bending gracefully in the wind and rustling quiet groves.",
        rationale="Classic East Asian poetic plant representing resilience, hollowness, and wind.",
        keywords=("bamboo", "stalk", "cane", "shoot", "hollow", "sway", "rustling", "grove"),
    ),
    ThemeSpec(
        name="pine & evergreens",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about evergreen pine trees, cedar scents, sharp pine needles, cones, and steadfast green in snow.",
        rationale="Winter-enduring conifers (pine needles, cedar) contrasting deciduous trees.",
        keywords=("pine", "evergreen", "cedar", "spruce", "fir", "cypress", "needle", "pinecone", "conifer", "hemlock", "resin"),
    ),
    ThemeSpec(
        name="seeds & roots",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about tiny seeds buried in soil, deep roots gripping dark earth, sprouting shoots, and hidden growth.",
        rationale="Underground/germination imagery symbolizing hidden potential and growth.",
        keywords=("seed", "root", "soil", "sprout", "acorn", "bulb", "germ", "dig", "plant", "underground", "dirt", "loam"),
    ),
    ThemeSpec(
        name="wildflowers & weeds",
        pillar="Flora & Botanical Life",
        anchor_text="A poem about wild roadside flowers, dandelions blowing in breeze, clover, thistles, and untamed growth.",
        rationale="Untamed roadside flora (dandelions, clover, thistles) in everyday poetry.",
        keywords=("wildflower", "weed", "dandelion", "clover", "thistle", "bramble", "nettle", "poppy", "buttercup", "meadow"),
    ),
    # --- Pillar 4: Fauna & Creatures ---
    ThemeSpec(
        name="birds & flight",
        pillar="Fauna & Creatures",
        anchor_text="A poem about birds soaring on open wings, sparrows, crows, cranes, robins, feathers, and morning birdsong.",
        rationale="One of the most frequent haiku subjects (sparrows, crows, cranes, wings).",
        keywords=("bird", "sparrow", "crow", "raven", "crane", "hawk", "eagle", "wing", "feather", "nest", "flock", "songbird", "swan"),
    ),
    ThemeSpec(
        name="cats",
        pillar="Fauna & Creatures",
        anchor_text="A poem about domestic or stray cats, purring kittens, curled tails, warm naps, whiskers, and soft paws.",
        rationale="Extremely common domestic/internet-era haiku subject in haiku_333K and prompts.",
        keywords=("cat", "kitten", "kitty", "feline", "purr", "meow", "whisker", "paw", "tabby", "stray", "nap"),
    ),
    ThemeSpec(
        name="dogs",
        pillar="Fauna & Creatures",
        anchor_text="A poem about loyal dogs, playful puppies, wagging tails, barking greetings, wet noses, and walks.",
        rationale="High-frequency companion animal topic distinct from feline imagery.",
        keywords=("dog", "puppy", "pup", "hound", "bark", "wag", "leash", "collar", "fetch", "kennel", "canine", "snout"),
    ),
    ThemeSpec(
        name="insects & fireflies",
        pillar="Fauna & Creatures",
        anchor_text="A poem about tiny insects, glowing fireflies at night, chirping crickets, humming bees, ants, and cicadas.",
        rationale="Classic small-scale haiku life (crickets, cicadas, bees, glowing fireflies).",
        keywords=("firefly", "cricket", "cicada", "bee", "ant", "beetle", "mosquito", "wasp", "dragonfly", "bug", "chirp", "buzz", "hive"),
    ),
    ThemeSpec(
        name="butterflies & moths",
        pillar="Fauna & Creatures",
        anchor_text="A poem about fluttering butterflies, painted wings, cocoons, transformation, and delicate night moths.",
        rationale="Delicate winged transformation imagery widely used in short poetry.",
        keywords=("butterfly", "moth", "caterpillar", "cocoon", "chrysalis", "monarch", "flutter", "wing", "larva"),
    ),
    ThemeSpec(
        name="fish & sea life",
        pillar="Fauna & Creatures",
        anchor_text="A poem about swimming fish, bright koi in ponds, whales, dolphins, crabs, coral reefs, and aquatic life.",
        rationale="Aquatic creatures (koi, whales, crabs, coral) distinct from ocean scenery.",
        keywords=("fish", "koi", "goldfish", "whale", "dolphin", "shark", "crab", "coral", "turtle", "jellyfish", "squid", "swim", "fin"),
    ),
    ThemeSpec(
        name="frogs & amphibians",
        pillar="Fauna & Creatures",
        anchor_text="A poem about frogs leaping into still ponds, tadpoles, green toads, splashing water, and dusk croaking.",
        rationale="Iconic haiku archetype (ponds, leaping frogs, croaking at dusk).",
        keywords=("frog", "toad", "tadpole", "croak", "leap", "ribbit", "splash", "newt", "salamander", "lily"),
    ),
    ThemeSpec(
        name="deer & wildlife",
        pillar="Fauna & Creatures",
        anchor_text="A poem about forest wildlife, gentle deer, shy foxes, squirrels, rabbits, bears, and wild woodland creatures.",
        rationale="Forest/wild mammals (deer, foxes, bears, rabbits) in outdoor encounters.",
        keywords=("deer", "fawn", "stag", "fox", "rabbit", "hare", "squirrel", "bear", "elk", "moose", "raccoon", "otter", "hedgehog"),
    ),
    ThemeSpec(
        name="spiders & webs",
        pillar="Fauna & Creatures",
        anchor_text="A poem about spiders spinning silk webs, fragile dew-beaded geometry, corners, and quiet patience.",
        rationale="Dew-covered webs and patience — a staple miniature nature observation.",
        keywords=("spider", "web", "cobweb", "silk", "spin", "thread", "arachnid", "weave", "strand", "corner"),
    ),
    ThemeSpec(
        name="wolves & predators",
        pillar="Fauna & Creatures",
        anchor_text="A poem about fierce wild predators, howling wolves, silent hunting owls, tigers, lions, and sharp claws.",
        rationale="Wild intensity (wolves, owls, hawks, lions) distinct from gentle fauna.",
        keywords=("wolf", "wolves", "owl", "lion", "tiger", "panther", "cobra", "snake", "claw", "fang", "hunt", "predator", "howl"),
    ),
    # --- Pillar 5: Sky, Light & Cosmos ---
    ThemeSpec(
        name="dawn & sunrise",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about early dawn, pink sunrise light, daybreak, awakening birds, rooster calls, and fresh morning.",
        rationale="First light, morning sky, and waking world — frequent haiku time-of-day anchor.",
        keywords=("dawn", "sunrise", "daybreak", "morning", "aurora", "first", "horizon", "awake", "rooster", "early", "east"),
    ),
    ThemeSpec(
        name="dusk & sunset",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about amber sunset, purple twilight, dusk falling, evening horizon, and fading golden daylight.",
        rationale="Twilight, fading light, and amber skies bridging day into night.",
        keywords=("dusk", "sunset", "twilight", "evening", "sundown", "amber", "violet", "west", "fade", "gloaming"),
    ),
    ThemeSpec(
        name="night",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about dark midnight, quiet nocturnal hours, deep blackness, sleeping world, and night air.",
        rationale="Darkness, midnight quiet, and nocturnal atmosphere beyond moon/stars alone.",
        keywords=("night", "midnight", "nocturne", "dark", "darkness", "nightfall", "insomnia", "slumber", "late", "witching"),
    ),
    ThemeSpec(
        name="moonlight",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about glowing silver moonlight, full moon, crescent moon, lunar reflections, and pale night glow.",
        rationale="Central traditional haiku symbol (tsuki) for reflection and silver light.",
        keywords=("moon", "moonlight", "lunar", "crescent", "fullmoon", "silver", "moonbeam", "pale", "glow", "waxing", "waning"),
    ),
    ThemeSpec(
        name="stars & constellations",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about twinkling stars, stargazing, constellations, milky way, meteor showers, and sparkling sky.",
        rationale="Night-sky expanse, stargazing, galaxies, and cosmic scale.",
        keywords=("star", "starlight", "stargaze", "constellation", "meteor", "milky", "twinkle", "sparkle", "comet", "galaxy", "sky"),
    ),
    ThemeSpec(
        name="clouds",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about drifting white clouds, towering cumulus, gray overcast skies, and shifting shapes overhead.",
        rationale="Drifting sky forms and shifting weather light common across all seasons.",
        keywords=("cloud", "cloudy", "overcast", "cumulus", "cirrus", "billow", "float", "drift", "skyline", "overhead"),
    ),
    ThemeSpec(
        name="shadows & silhouettes",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about long shadows, stark silhouettes, interplay of light and dark, shade, and fading outlines.",
        rationale="Contrast between light and dark shapes — quintessential visual haiku craft.",
        keywords=("shadow", "silhouette", "shade", "dim", "outline", "contrast", "dark", "cast", "profile", "umbra", "glimmer"),
    ),
    ThemeSpec(
        name="eclipse & cosmos",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about solar eclipse, planets, deep outer space, orbits, astronauts, void, and cosmic wonder.",
        rationale="Space, planets, comets, and astronomical awe common in modern prompts.",
        keywords=("eclipse", "cosmos", "space", "planet", "orbit", "saturn", "mars", "nebula", "void", "universe", "astronaut", "solar"),
    ),
    ThemeSpec(
        name="rainbows",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about bright rainbows arcing after rain, prism colors, fleeting spectral light across wet sky.",
        rationale="Post-storm color and fleeting optical phenomena.",
        keywords=("rainbow", "prism", "spectrum", "arc", "indigo", "violet", "color", "colors", "afterrain", "shimmer"),
    ),
    ThemeSpec(
        name="fire & candlelight",
        pillar="Sky, Light & Cosmos",
        anchor_text="A poem about warm flickering candlelight, campfires, glowing embers, paper lanterns, sparks, and flame.",
        rationale="Warm artificial/elemental glow (campfires, embers, lanterns, hearths).",
        keywords=("fire", "flame", "candle", "candlelight", "lantern", "ember", "spark", "campfire", "bonfire", "hearth", "smoke", "ash"),
    ),
    # --- Pillar 6: Emotions & Inner Life ---
    ThemeSpec(
        name="solitude",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about solitude, being alone, quiet isolation, single footsteps, and solitary introspection.",
        rationale="Quiet aloneness and introspection — the defining emotional register of haiku.",
        keywords=("alone", "solitude", "lonely", "loneliness", "solitary", "empty", "isolated", "solo", "single", "apart", "hermit"),
    ),
    ThemeSpec(
        name="joy & gratitude",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about pure joy, smiles, laughter, happiness, celebration, warmth, and simple gratitude.",
        rationale="Uplifting happiness, laughter, and simple appreciation of small moments.",
        keywords=("joy", "happy", "happiness", "smile", "laugh", "laughter", "glad", "delight", "bliss", "cheer", "grateful", "thankful"),
    ),
    ThemeSpec(
        name="melancholy & grief",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about deep sadness, tears, weeping, sorrow, mourning loss, and quiet melancholy heaviness.",
        rationale="Sadness, mourning, tears, and quiet heaviness prominent in modern haikus.",
        keywords=("sad", "sadness", "sorrow", "grief", "tears", "weep", "cry", "mourn", "loss", "melancholy", "blues", "heavy", "hurt"),
    ),
    ThemeSpec(
        name="hope & renewal",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about quiet hope, resilience, healing, rising again, faith in tomorrow, and fresh beginnings.",
        rationale="Resilience, new beginnings, and quiet optimism after hardship.",
        keywords=("hope", "hopeful", "heal", "healing", "rise", "renew", "renewal", "tomorrow", "faith", "trust", "courage", "brave"),
    ),
    ThemeSpec(
        name="anxiety & fear",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about anxiety, racing thoughts, fear, panic, trembling worry, dread, and restless unease.",
        rationale="Worry, dread, and restlessness — frequent in contemporary haiku_333K rows.",
        keywords=("fear", "afraid", "scared", "anxious", "anxiety", "worry", "panic", "dread", "nervous", "tremble", "terror", "stress"),
    ),
    ThemeSpec(
        name="peace & stillness",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about serene peace, deep calm, tranquility, harmony, gentle breath, and unhurried stillness.",
        rationale="Calm, serenity, and meditative balance distinct from loneliness.",
        keywords=("peace", "peaceful", "calm", "serene", "serenity", "tranquil", "stillness", "gentle", "harmony", "rest", "ease", "quiet"),
    ),
    ThemeSpec(
        name="anger & conflict",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about anger, rage, shouting, bitter arguments, fury, tension, and burning frustration.",
        rationale="Frustration, tension, and sharp emotion present in unfiltered modern corpora.",
        keywords=("anger", "angry", "rage", "fury", "mad", "bitter", "fight", "shout", "scream", "hate", "wrath", "clash", "war"),
    ),
    ThemeSpec(
        name="wonder & awe",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about childlike wonder, breathless awe, mystery, astonishment, magic, and marveling at beauty.",
        rationale="Curiosity, astonishment, and reverence before beauty or scale.",
        keywords=("wonder", "awe", "amaze", "marvel", "magic", "mystery", "curious", "astonish", "sacred", "beauty", "sublime"),
    ),
    ThemeSpec(
        name="longing & nostalgia",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about longing, yearning, nostalgia, homesickness, wistful memories, and missing bygone days.",
        rationale="Yearning for distant places, people, or bygone days (mono no aware).",
        keywords=("longing", "yearn", "miss", "missing", "nostalgia", "wistful", "homesick", "bygone", "yesterday", "distant", "ache"),
    ),
    ThemeSpec(
        name="humor & irony",
        pillar="Emotions & Inner Life",
        anchor_text="A poem about funny jokes, playful sarcasm, irony, quirky punchlines, silly mishaps, and dry wit.",
        rationale="Playful wit, sarcasm, and punchlines abundant in web-scraped English haikus.",
        keywords=("funny", "joke", "irony", "sarcasm", "silly", "quirky", "wit", "witty", "weird", "oops", "pizza", "taco", "pun"),
    ),
    # --- Pillar 7: Relationships & Humanity ---
    ThemeSpec(
        name="romantic love",
        pillar="Relationships & Humanity",
        anchor_text="A poem about romantic love, kisses, lovers holding hands, warm embraces, devotion, and tender hearts.",
        rationale="Affection, devotion, kisses, and intimacy — top human theme in statworx/haiku.",
        keywords=("love", "lover", "kiss", "embrace", "romance", "darling", "sweetheart", "heart", "tender", "adore", "marry", "wedding"),
    ),
    ThemeSpec(
        name="heartbreak",
        pillar="Relationships & Humanity",
        anchor_text="A poem about heartbreak, broken promises, breakups, unrequited love, betrayal, and empty beds.",
        rationale="Breakups, unrequited love, and emotional distance (distinct from general grief).",
        keywords=("heartbreak", "breakup", "broken", "cheated", "betray", "ex", "divorce", "unrequited", "shatter", "apart", "cold"),
    ),
    ThemeSpec(
        name="friendship",
        pillar="Relationships & Humanity",
        anchor_text="A poem about loyal friendship, trusted companions, shared jokes, supportive hugs, and lasting bonds.",
        rationale="Companionship, shared laughter, and loyal bonds outside romance.",
        keywords=("friend", "friends", "friendship", "buddy", "pal", "companion", "trust", "bond", "loyal", "crew", "together", "hug"),
    ),
    ThemeSpec(
        name="family & home",
        pillar="Relationships & Humanity",
        anchor_text="A poem about family, mother, father, siblings, grandparents, cozy home warmth, and domestic belonging.",
        rationale="Parents, siblings, warmth of home, and domestic belonging.",
        keywords=("family", "mother", "mom", "father", "dad", "sister", "brother", "grandma", "grandpa", "home", "baby", "child", "kin"),
    ),
    ThemeSpec(
        name="childhood",
        pillar="Relationships & Humanity",
        anchor_text="A poem about childhood innocence, playgrounds, swings, toys, scraped knees, summer games, and youth.",
        rationale="Innocence, play, playgrounds, and youth remembered or observed.",
        keywords=("childhood", "kid", "kids", "boy", "girl", "toy", "playground", "swing", "innocent", "youth", "kite", "chalk", "crayon"),
    ),
    ThemeSpec(
        name="aging & wisdom",
        pillar="Relationships & Humanity",
        anchor_text="A poem about growing old, silver hair, wrinkles, steady patience, life lessons, and quiet earned wisdom.",
        rationale="Gray hair, wrinkles, maturity, and lived perspective.",
        keywords=("aging", "aged", "elder", "wrinkle", "gray", "grey", "wisdom", "wise", "years", "silver", "cane", "old", "mature"),
    ),
    ThemeSpec(
        name="strangers & crowds",
        pillar="Relationships & Humanity",
        anchor_text="A poem about passing strangers, busy crowds, anonymous faces, overheard voices, and shared public spaces.",
        rationale="Passing faces, shared human spaces, and anonymity in public life.",
        keywords=("stranger", "crowd", "crowded", "faces", "passerby", "public", "anon", "anonymous", "queue", "street", "everyone"),
    ),
    ThemeSpec(
        name="parting & farewell",
        pillar="Relationships & Humanity",
        anchor_text="A poem about saying goodbye, bittersweet farewells, departures, waving hands, and parting ways.",
        rationale="Goodbyes, departures, and bittersweet thresholds.",
        keywords=("goodbye", "farewell", "parting", "leave", "leaving", "depart", "departure", "wave", "gone", "adieu", "separate"),
    ),
    ThemeSpec(
        name="empathy & kindness",
        pillar="Relationships & Humanity",
        anchor_text="A poem about gentle kindness, empathy, lending a hand, mercy, forgiveness, and comforting warmth.",
        rationale="Compassion, gentle help, and quiet human warmth.",
        keywords=("kind", "kindness", "empathy", "mercy", "forgive", "gentle", "compassion", "help", "care", "comfort", "grace", "share"),
    ),
    ThemeSpec(
        name="identity & self",
        pillar="Relationships & Humanity",
        anchor_text="A poem about personal identity, looking in the mirror, wearing masks, self-discovery, and authenticity.",
        rationale="Mirrors, self-discovery, masks, and personal growth.",
        keywords=("identity", "self", "mirror", "mask", "soul", "ego", "name", "reflect", "authentic", "truth", "become", "who"),
    ),
    # --- Pillar 8: Daily Life, Food & Home ---
    ThemeSpec(
        name="coffee & tea",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about hot coffee, fragrant green tea, steaming mugs, espresso, porcelain teacups, and cozy sips.",
        rationale="One of the single most requested modern haiku prompt topics (steam, mugs, rituals).",
        keywords=("coffee", "tea", "espresso", "latte", "caffeine", "mug", "cup", "teacup", "matcha", "brew", "sip", "steam", "kettle"),
    ),
    ThemeSpec(
        name="cooking & bread",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about kitchen cooking, baking warm bread, ovens, spices, simmering soup, and homemade aromas.",
        rationale="Kitchen warmth, baking, aromas, and culinary craft.",
        keywords=("cook", "cooking", "bake", "baking", "bread", "oven", "kitchen", "soup", "spice", "flour", "dough", "recipe", "butter"),
    ),
    ThemeSpec(
        name="meals & feasts",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about shared meals, ripe fruit, wine, dinner tables, desserts, ramen, and savory feasts.",
        rationale="Dining, fruit, wine, sweets, and shared tables beyond morning drinks.",
        keywords=("meal", "dinner", "lunch", "feast", "table", "wine", "apple", "peach", "rice", "noodle", "cake", "sweet", "taste", "eat"),
    ),
    ThemeSpec(
        name="sleep & dreams",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about deep sleep, vivid dreams, nightmares, soft pillows, heavy eyelids, and drifting unconsciousness.",
        rationale="Rest, insomnia, pillows, and surreal dreamscapes.",
        keywords=("sleep", "dream", "dreaming", "nap", "pillow", "blanket", "bed", "snore", "yawn", "nightmare", "doze", "slumber"),
    ),
    ThemeSpec(
        name="morning routines",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about waking up, alarm clocks, snooze buttons, brushing teeth, stretching, and starting the day.",
        rationale="Alarm clocks, waking up, stretching, and starting the day.",
        keywords=("alarm", "snooze", "wake", "waking", "shower", "stretch", "toothbrush", "breakfast", "toast", "routine", "monday"),
    ),
    ThemeSpec(
        name="books & reading",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about reading books, turning dusty pages, quiet libraries, bookmarks, stories, and paper scent.",
        rationale="Libraries, turning pages, ink, and quiet study — popular prompt domain.",
        keywords=("book", "books", "read", "reading", "library", "page", "pages", "chapter", "novel", "story", "shelf", "bookmark"),
    ),
    ThemeSpec(
        name="windows & doorways",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about looking through windows, open doorways, thresholds, curtains, porches, and frames of light.",
        rationale="Thresholds framing the outside world from indoors (very common haiku trope).",
        keywords=("window", "windowpane", "door", "doorway", "threshold", "porch", "curtain", "glass", "sill", "gate", "balcony"),
    ),
    ThemeSpec(
        name="rainy days indoors",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about staying cozy indoors during rain, soft blankets, shelter, fireplace warmth, and dry refuge.",
        rationale="Cozy blankets, shelter, and indoor refuge while weather passes outside.",
        keywords=("cozy", "indoors", "shelter", "sofa", "couch", "rug", "sweater", "warm", "fireplace", "roof", "snug", "refuge"),
    ),
    ThemeSpec(
        name="clothing & fabrics",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about coats, wool scarves, worn shoes, laundry lines, silk sleeves, hats, and woven textiles.",
        rationale="Coats, scarves, shoes, laundry, and tactile everyday garments.",
        keywords=("coat", "scarf", "shoe", "shoes", "boot", "boots", "hat", "shirt", "dress", "wool", "silk", "laundry", "sock", "pocket"),
    ),
    ThemeSpec(
        name="cleaning & chores",
        pillar="Daily Life, Food & Home",
        anchor_text="A poem about sweeping floors, washing dishes, dusting shelves, tidying rooms, and calm everyday chores.",
        rationale="Sweeping, dishes, errands, and finding mindfulness in mundane tasks.",
        keywords=("sweep", "broom", "dish", "dishes", "wash", "clean", "dust", "scrub", "mop", "tidy", "chore", "trash", "errand"),
    ),
    # --- Pillar 9: City, Work & Technology ---
    ThemeSpec(
        name="city streets",
        pillar="City, Work & Technology",
        anchor_text="A poem about bustling city streets, neon signs, glowing alleys, skyscrapers, sidewalks, and urban nights.",
        rationale="Neon lights, alleys, skylines, and sidewalks — core urban haiku setting.",
        keywords=("city", "urban", "street", "neon", "alley", "sidewalk", "skyline", "skyscraper", "concrete", "downtown", "lamp"),
    ),
    ThemeSpec(
        name="commuting & trains",
        pillar="City, Work & Technology",
        anchor_text="A poem about commuter trains, subway platforms, buses, railway tracks, tickets, and daily transit.",
        rationale="Subways, buses, stations, and rhythmic transit imagery.",
        keywords=("train", "subway", "metro", "bus", "station", "platform", "rail", "track", "commute", "ticket", "fare", "ride"),
    ),
    ThemeSpec(
        name="work & burnout",
        pillar="City, Work & Technology",
        anchor_text="A poem about office work, boring meetings, tight deadlines, bosses, overtime, stress, and job burnout.",
        rationale="Offices, Mondays, deadlines, and workplace exhaustion (huge in haiku_333K).",
        keywords=("work", "office", "job", "boss", "meeting", "deadline", "email", "cubicle", "desk", "burnout", "tired", "weekend"),
    ),
    ThemeSpec(
        name="money & ambition",
        pillar="City, Work & Technology",
        anchor_text="A poem about money, wealth, paying bills, debt, career hustle, greed, coins, and chasing success.",
        rationale="Wealth, hustle, bills, and striving in modern society.",
        keywords=("money", "cash", "coin", "gold", "rich", "poor", "bill", "bills", "debt", "pay", "salary", "greed", "profit", "success"),
    ),
    ThemeSpec(
        name="screens & internet",
        pillar="City, Work & Technology",
        anchor_text="A poem about glowing phone screens, scrolling social media, wifi, notifications, memes, and digital life.",
        rationale="Phones, scrolling, notifications, and digital distraction.",
        keywords=("phone", "screen", "scroll", "wifi", "internet", "online", "app", "tweet", "pixel", "laptop", "click", "battery", "glow"),
    ),
    ThemeSpec(
        name="artificial intelligence",
        pillar="City, Work & Technology",
        anchor_text="A poem about artificial intelligence, robots, algorithms, neural networks, code, silicon, and digital minds.",
        rationale="Algorithms, robots, code, and human-AI reflection (frequent in modern prompts).",
        keywords=("robot", "ai", "algorithm", "code", "coding", "neural", "silicon", "chip", "data", "model", "prompt", "bug", "bot"),
    ),
    ThemeSpec(
        name="machines & industry",
        pillar="City, Work & Technology",
        anchor_text="A poem about engines, turning gears, steel factories, pistons, steam locomotives, and industrial power.",
        rationale="Engines, gears, factories, and mechanical rhythms.",
        keywords=("engine", "gear", "machine", "factory", "steel", "iron", "rust", "metal", "steam", "wire", "motor", "oil", "wrench"),
    ),
    ThemeSpec(
        name="bridges & architecture",
        pillar="City, Work & Technology",
        anchor_text="A poem about stone bridges, high towers, arches, cathedrals, crumbling ruins, temples, and architecture.",
        rationale="Towers, stone arches, ruins, and human-built landmarks.",
        keywords=("bridge", "tower", "arch", "wall", "ruin", "ruins", "castle", "pillar", "roof", "brick", "stair", "stairs", "hall"),
    ),
    ThemeSpec(
        name="traffic & noise",
        pillar="City, Work & Technology",
        anchor_text="A poem about heavy car traffic, honking horns, wailing sirens, headlights, exhaust, and loud city noise.",
        rationale="Sirens, horns, rush hour, and urban sensory overload.",
        keywords=("traffic", "car", "cars", "horn", "siren", "honk", "highway", "brake", "noise", "loud", "roar", "engine", "headlight"),
    ),
    ThemeSpec(
        name="school & learning",
        pillar="City, Work & Technology",
        anchor_text="A poem about classrooms, homework, exams, teachers, chalkboards, graduation, study, and learning.",
        rationale="Classrooms, exams, study, and curiosity in education.",
        keywords=("school", "class", "exam", "test", "study", "homework", "teacher", "student", "college", "grade", "lesson", "learn"),
    ),
    # --- Pillar 10: Time, Art, Myth & Reflection ---
    ThemeSpec(
        name="passage of time",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about the passage of time, ticking clocks, hourglasses, fleeting seconds, calendars, and seasons turning.",
        rationale="Clocks, ticking seconds, hourglasses, and fleeting moments.",
        keywords=("time", "clock", "tick", "hour", "minute", "second", "moment", "forever", "hourglass", "calendar", "passing", "soon"),
    ),
    ThemeSpec(
        name="memory",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about fading memories, old photographs, echoes of the past, keepsakes, forgetting, and recollection.",
        rationale="Echoes, photographs, keepsakes, and what lingers in the mind.",
        keywords=("memory", "memories", "remember", "forget", "photo", "photograph", "echo", "past", "recall", "trace", "keepsake", "mind"),
    ),
    ThemeSpec(
        name="mortality & impermanence",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about death, mortality, graves, ashes, fading life, impermanence, and everything passing away.",
        rationale="Transience, ashes, fading bloom — the philosophical heart of classical haiku.",
        keywords=("death", "die", "dead", "grave", "ashes", "dust", "mortal", "fade", "vanish", "brief", "fleeting", "funeral", "skull"),
    ),
    ThemeSpec(
        name="silence",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about profound silence, hush, unspoken words, pauses between sounds, muteness, and quiet air.",
        rationale="Pauses, quietude, and unspoken space between sounds.",
        keywords=("silence", "silent", "hush", "quiet", "mute", "unspoken", "pause", "still", "noiseless", "whisper", "softly"),
    ),
    ThemeSpec(
        name="music & song",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about music, melodies, singing voices, guitars, pianos, violins, drums, jazz, and rhythmic sound.",
        rationale="Melodies, instruments, rhythm, and singing.",
        keywords=("music", "song", "sing", "melody", "piano", "guitar", "violin", "drum", "flute", "jazz", "rhythm", "chord", "note"),
    ),
    ThemeSpec(
        name="painting & visual art",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about painting, wet ink brushstrokes, canvas, watercolor, sculpture, museums, and vibrant color.",
        rationale="Brushstrokes, ink, canvas, color, and sculpture.",
        keywords=("paint", "painting", "brush", "canvas", "ink", "art", "artist", "museum", "gallery", "statue", "sketch", "color", "hue"),
    ),
    ThemeSpec(
        name="writing & poetry",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about writing poetry, blank pages, pens, words, metaphors, counting syllables, and literary craft.",
        rationale="Pens, blank pages, verse, and the act of crafting words.",
        keywords=("write", "writing", "pen", "pencil", "paper", "word", "words", "verse", "poet", "poetry", "rhyme", "ink", "notebook"),
    ),
    ThemeSpec(
        name="travel & journeys",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about travel, open roads, wandering paths, suitcases, maps, airplanes, and distant horizons.",
        rationale="Open roads, wandering, maps, airports, and distant horizons.",
        keywords=("travel", "road", "path", "journey", "wander", "map", "compass", "airport", "plane", "flight", "suitcase", "miles"),
    ),
    ThemeSpec(
        name="myth & folklore",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about myths, legends, ghosts, spirits, dragons, fairies, witches, magic spells, and ancient folklore.",
        rationale="Ghosts, dragons, legends, magic, and fantasy motifs in modern prompts.",
        keywords=("ghost", "spirit", "dragon", "myth", "legend", "fairy", "witch", "spell", "angel", "demon", "vampire", "magic", "curse"),
    ),
    ThemeSpec(
        name="spirituality & zen",
        pillar="Time, Art, Myth & Reflection",
        anchor_text="A poem about zen meditation, temple bells, prayer, incense smoke, breath, mindfulness, and inner enlightenment.",
        rationale="Temples, bells, meditation, breath, and mindful presence.",
        keywords=("zen", "temple", "shrine", "bell", "incense", "prayer", "pray", "meditate", "buddha", "breath", "sacred", "monk", "peace"),
    ),
)

THEME_NAMES: tuple[str, ...] = tuple(spec.name for spec in THEME_TAXONOMY)
THEME_BY_NAME: dict[str, ThemeSpec] = {spec.name: spec for spec in THEME_TAXONOMY}
_THEME_ANCHORS: tuple[str, ...] = tuple(spec.anchor_text for spec in THEME_TAXONOMY)
_THEME_KW_SETS: tuple[frozenset[str], ...] = tuple(frozenset(spec.keywords) for spec in THEME_TAXONOMY)

# Precompute stem prefixes (>=4 chars) for fast lightweight lexical fallback.
_THEME_STEM_SETS: tuple[frozenset[str], ...] = tuple(
    frozenset(w[:5] for w in spec.keywords if len(w) >= 5) for spec in THEME_TAXONOMY
)

# Lazily populated caches so bi-encoder weights & 100 anchors encode only once.
_BIENCODER_CACHE: dict[str, Any] = {}
_THEME_EMB_CACHE: dict[str, np.ndarray] = {}


def has_sentence_transformers() -> bool:
    """Return True if `sentence_transformers` is installed in the current env."""
    return importlib.util.find_spec("sentence_transformers") is not None


def has_gpu_for_embeddings() -> bool:
    """Return True if PyTorch detects a CUDA or MPS accelerator."""
    try:
        import torch

        if torch.cuda.is_available():
            return True
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def _get_biencoder(model_name: str = DEFAULT_EMBEDDING_MODEL, device: str | None = None) -> tuple[Any, np.ndarray]:
    """Lazy-load `SentenceTransformer` and precompute normalized 100-theme anchors."""
    cache_key = f"{model_name}::{device or 'auto'}"
    if cache_key not in _BIENCODER_CACHE:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name, device=device)
        theme_embs = model.encode(
            list(_THEME_ANCHORS),
            batch_size=len(_THEME_ANCHORS),
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        _BIENCODER_CACHE[cache_key] = model
        _THEME_EMB_CACHE[cache_key] = theme_embs
    return _BIENCODER_CACHE[cache_key], _THEME_EMB_CACHE[cache_key]


def select_adaptive_themes(
    scores_row: np.ndarray,
    *,
    min_top1: float = 0.48,
    min_extra: float = 0.52,
    max_margin: float = 0.06,
    max_themes: int = 3,
) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Select 0 to `max_themes` themes from one row of cosine similarities.

    Rules (approved `v3-multitheme` adaptive policy):
      - Always require top-1 score >= `min_top1` (0.48).
      - Add up to `max_themes - 1` secondary themes when score >= `min_extra` (0.52)
        AND within `max_margin` (0.06) of the top-1 score.
    """
    arr = np.asarray(scores_row, dtype=np.float32).reshape(-1)
    if arr.size == 0 or max_themes <= 0:
        return (), ()

    order = np.argsort(-arr)
    top_idx = int(order[0])
    top_score = float(arr[top_idx])
    if top_score < min_top1:
        return (), ()

    chosen_names = [THEME_NAMES[top_idx]]
    chosen_scores = [round(top_score, 4)]

    for idx in order[1:]:
        if len(chosen_names) >= max_themes:
            break
        score = float(arr[int(idx)])
        if score >= min_extra and (top_score - score) <= max_margin:
            chosen_names.append(THEME_NAMES[int(idx)])
            chosen_scores.append(round(score, 4))
        else:
            break

    return tuple(chosen_names), tuple(chosen_scores)


def _score_text_lexical(text: str) -> np.ndarray:
    """Compute a deterministic `[100]` theme score array using curated keywords."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    if not words:
        return np.zeros(len(THEME_TAXONOMY), dtype=np.float32)

    word_set = set(words)
    stem_set = {w[:5] for w in word_set if len(w) >= 5}
    scores = np.zeros(len(THEME_TAXONOMY), dtype=np.float32)
    for i, (kw_set, st_set) in enumerate(zip(_THEME_KW_SETS, _THEME_STEM_SETS, strict=True)):
        exact_hits = len(word_set & kw_set)
        stem_hits = len(stem_set & st_set) - min(exact_hits, len(stem_set & st_set))
        raw = exact_hits + 0.5 * max(0, stem_hits)
        if raw > 0:
            # Smooth saturating score in (0, 1] favoring multiple distinct cues.
            scores[i] = float(min(1.0, 1.0 - math.exp(-0.85 * raw)))
    return scores


def tag_haikus_lexical(
    texts: Sequence[str],
    *,
    max_themes: int = 3,
    min_score: float = 0.25,
) -> tuple[list[tuple[str, ...]], list[tuple[float, ...]]]:
    """Deterministic CPU fallback multi-theme tagger using curated keywords."""
    all_themes: list[tuple[str, ...]] = []
    all_scores: list[tuple[float, ...]] = []
    for text in texts:
        row = _score_text_lexical(text)
        order = np.argsort(-row)
        names: list[str] = []
        scores: list[float] = []
        for idx in order[:max_themes]:
            sc = float(row[int(idx)])
            if sc < min_score:
                break
            names.append(THEME_NAMES[int(idx)])
            scores.append(round(sc, 4))
        all_themes.append(tuple(names))
        all_scores.append(tuple(scores))
    return all_themes, all_scores


def tag_haikus_embedding(
    texts: Sequence[str],
    *,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 256,
    min_top1: float = 0.48,
    min_extra: float = 0.52,
    max_margin: float = 0.06,
    max_themes: int = 3,
    device: str | None = None,
    show_progress_bar: bool = False,
) -> tuple[list[tuple[str, ...]], list[tuple[float, ...]]]:
    """Zero-shot semantic multi-theme tagging via bi-encoder cosine similarity."""
    if not texts:
        return [], []
    model, theme_embs = _get_biencoder(model_name=model_name, device=device)

    all_themes: list[tuple[str, ...]] = []
    all_scores: list[tuple[float, ...]] = []
    # Process in chunks to bound peak RAM on 371k haikus.
    chunk_size = max(batch_size * 16, 4096)
    for start in range(0, len(texts), chunk_size):
        chunk = list(texts[start : start + chunk_size])
        embs = model.encode(
            chunk,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar and (len(texts) <= chunk_size),
            convert_to_numpy=True,
        ).astype(np.float32)
        sim_mat = embs @ theme_embs.T  # [chunk, 100]
        for row in sim_mat:
            names, scores = select_adaptive_themes(
                row,
                min_top1=min_top1,
                min_extra=min_extra,
                max_margin=max_margin,
                max_themes=max_themes,
            )
            all_themes.append(names)
            all_scores.append(scores)
    return all_themes, all_scores


def tag_haikus(
    texts: Sequence[str],
    *,
    mode: str = "auto",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 256,
    max_themes: int = 3,
    min_top1: float = 0.48,
    min_extra: float = 0.52,
    max_margin: float = 0.06,
    device: str | None = None,
    show_progress_bar: bool = False,
) -> tuple[list[tuple[str, ...]], list[tuple[float, ...]], str]:
    """Tag haikus with 1-3 semantic themes using the selected strategy.

    Returns:
        `(themes_list, scores_list, method_used)` where `method_used` is either
        `model_name` (e.g. `"BAAI/bge-base-en-v1.5"`) or `"lexical"`.
    """
    if mode not in ("auto", "embedding", "lexical"):
        raise ValueError(f"Unsupported theme tagger mode={mode!r}; expected 'auto', 'embedding', or 'lexical'.")

    use_embedding = mode == "embedding" or (
        mode == "auto" and has_sentence_transformers() and has_gpu_for_embeddings()
    )
    if use_embedding:
        themes, scores = tag_haikus_embedding(
            texts,
            model_name=model_name,
            batch_size=batch_size,
            min_top1=min_top1,
            min_extra=min_extra,
            max_margin=max_margin,
            max_themes=max_themes,
            device=device,
            show_progress_bar=show_progress_bar,
        )
        return themes, scores, model_name

    if mode == "auto":
        logger.warning(
            "GPU or sentence-transformers unavailable; falling back to deterministic CPU lexical theme tagger."
        )
    themes, scores = tag_haikus_lexical(texts, max_themes=max_themes)
    return themes, scores, "lexical"


def compute_corpus_idf(texts: Sequence[str]) -> dict[str, float]:
    """Compute smoothed IDF weights `log((N + 1) / (df + 1)) + 1.0` on a split.

    Always fit strictly on the **training split** to prevent train/val/test leakage.
    """
    n_docs = len(texts)
    if n_docs == 0:
        return {}
    df: Counter[str] = Counter()
    for text in texts:
        unique_words = {
            w for w in _CONTENT_WORD_RE.findall(text.lower()) if w not in _STOPWORDS
        }
        df.update(unique_words)
    return {
        word: math.log((n_docs + 1.0) / (count + 1.0)) + 1.0
        for word, count in df.items()
    }


def extract_idf_keywords(
    lines: Sequence[str],
    idf_map: dict[str, float] | None = None,
    *,
    max_words: int = 2,
) -> tuple[str, ...]:
    """Extract the most informative concrete nouns/words from a haiku's lines.

    Ranks distinct non-stopword content words by descending corpus IDF weight
    (so vivid short words like `moon`, `frost`, `rain` outrank generic long words).
    Falls back to descending word length when `idf_map` is `None`.
    """
    candidates: list[str] = []
    seen: set[str] = set()
    for line in lines:
        for word in _CONTENT_WORD_RE.findall(line.lower()):
            if word in _STOPWORDS or word in seen:
                continue
            seen.add(word)
            candidates.append(word)
    if not candidates or max_words <= 0:
        return ()

    if idf_map is not None:
        # Unknown words (rare poetic nouns in val/test) tie with singleton train words.
        max_idf = max(idf_map.values(), default=1.0)
        ranked = sorted(candidates, key=lambda w: (idf_map.get(w, max_idf), len(w)), reverse=True)[:max_words]
    else:
        ranked = sorted(candidates, key=len, reverse=True)[:max_words]

    ranked_set = set(ranked)
    return tuple(w for w in candidates if w in ranked_set)


def _clean_prompt_for_similarity(prompt: str) -> str:
    """Strip instruction boilerplate so adherence reflects topical content."""
    lower = prompt.lower().strip()
    m = re.search(r"\b(?:about|on|of|for|inspired by|capturing|describing)\s+(.+)", lower)
    clause = m.group(1) if m else lower
    clause = re.split(r"[.;!?]", clause, maxsplit=1)[0]
    words = [w for w in _CONTENT_WORD_RE.findall(clause) if w not in _STOPWORDS]
    return " ".join(words) if words else lower


def score_topic_adherence(
    prompts: Sequence[str],
    generations: Sequence[str],
    *,
    mode: str = "auto",
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    batch_size: int = 128,
    device: str | None = None,
) -> tuple[list[float], str]:
    """Score how faithfully each generated haiku reflects its requested topic.

    Returns:
        `(scores, method_used)` where each score is in `[0.0, 1.0]`.
        Empty generations always receive `0.0`.
    """
    if len(prompts) != len(generations):
        raise ValueError(f"Length mismatch: {len(prompts)} prompts vs. {len(generations)} generations.")
    if not prompts:
        return [], "lexical"
    if mode not in ("auto", "embedding", "lexical"):
        raise ValueError(f"Unsupported topic adherence mode={mode!r}; expected 'auto', 'embedding', or 'lexical'.")

    use_embedding = mode == "embedding" or (
        mode == "auto" and has_sentence_transformers() and has_gpu_for_embeddings()
    )
    if use_embedding:
        model, _ = _get_biencoder(model_name=model_name, device=device)
        clean_prompts = [_clean_prompt_for_similarity(p) for p in prompts]
        safe_gens = [g.strip() for g in generations]
        p_embs = model.encode(
            clean_prompts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        g_embs = model.encode(
            safe_gens,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        dots = np.sum(p_embs * g_embs, axis=-1)
        scores = [
            0.0 if not g.strip() else round(float(max(0.0, min(1.0, d))), 4)
            for g, d in zip(safe_gens, dots, strict=True)
        ]
        return scores, model_name

    # Deterministic CPU lexical + 100-theme taxonomy fallback.
    scores = []
    for prompt, gen in zip(prompts, generations, strict=True):
        gen_clean = gen.strip()
        if not gen_clean:
            scores.append(0.0)
            continue
        p_clean = _clean_prompt_for_similarity(prompt)
        p_words = {w for w in _CONTENT_WORD_RE.findall(p_clean.lower()) if w not in _STOPWORDS}
        g_words = {w for w in _CONTENT_WORD_RE.findall(gen_clean.lower()) if w not in _STOPWORDS}

        # Direct content-word / 5-char stem overlap.
        if p_words:
            p_stems = {w[:5] for w in p_words if len(w) >= 5}
            g_stems = {w[:5] for w in g_words if len(w) >= 5}
            word_hits = len(p_words & g_words)
            stem_hits = len(p_stems & g_stems) - min(word_hits, len(p_stems & g_stems))
            lex_score = min(1.0, (word_hits + 0.6 * max(0, stem_hits)) / len(p_words))
        else:
            lex_score = 0.0

        # Shared 100-theme taxonomy overlap (captures synonyms like frost <-> winter).
        p_vec = _score_text_lexical(p_clean)
        g_vec = _score_text_lexical(gen_clean)
        p_themes = {i for i, v in enumerate(p_vec) if v > 0.0}
        g_themes = {i for i, v in enumerate(g_vec) if v > 0.0}
        if p_themes and g_themes:
            jaccard = len(p_themes & g_themes) / len(p_themes | g_themes)
            recall = len(p_themes & g_themes) / len(p_themes)
            tax_score = 0.4 * jaccard + 0.6 * recall
        else:
            tax_score = 0.0

        combined = 0.6 * lex_score + 0.4 * tax_score
        scores.append(round(float(max(0.0, min(1.0, combined))), 4))
    return scores, "lexical"


def render_taxonomy_markdown() -> str:
    """Render the complete 100-theme taxonomy & rationale guide as Markdown."""
    lines: list[str] = [
        "# `haiku-lm-lab` 100-Theme Semantic Taxonomy (`v3-multitheme`)",
        "",
        "This document defines the **100 curated themes** used to multi-label the `haiku-lm-lab`",
        "pretraining and SFT corpora (**371,304** pretraining haikus + **22,099** strict 5-7-5 SFT haikus).",
        "",
        "## Design Principles",
        "",
        "- **50 / 50 Balance:** Pillars 1–5 (50 themes) cover classical haiku *kigo* (seasons, landscapes, flora, fauna, sky); Pillars 6–10 (50 themes) cover human, emotional, domestic, urban, modern, and reflective themes common in English corpora (`taucris/haiku_333K`, `statworx/haiku`, `davanstrien/haiku_prompts`).",
        "- **Semantic Tagging (`BAAI/bge-base-en-v1.5`):** Instead of using literal longest words from a poem (which creates a lexical copy-shortcut), each haiku is encoded with a 109M bi-encoder and compared against the 100 normalized theme anchor descriptions (~3–4 min / ~0.5 CU on Colab L4).",
        "- **Adaptive Multi-Theme Policy (1–3 themes):** Keep top-1 if cosine similarity `>= 0.48`, plus up to 2 secondary themes if `>= 0.52` and within `0.06` of top-1.",
        "- **Deterministic CPU Fallback:** On CPU-only environments or unit tests without a GPU, `haiku_lab.themes.tag_haikus(..., mode='auto')` falls back cleanly to curated keyword/stem matching + corpus-IDF keywords (fit strictly on the training split to prevent leakage).",
        "- **Dynamic Multi-View Training (NB01–NB04):** Each epoch samples 1 prompt view per haiku (`45%` single semantic theme, `25%` two-theme pair, `15%` concrete keyword, `15%` unconditional dropout) with `+0%` extra GPU steps.",
        "",
    ]

    idx = 1
    for p_num, pillar in enumerate(THEME_PILLARS, start=1):
        pillar_specs = [s for s in THEME_TAXONOMY if s.pillar == pillar]
        lines.extend(
            [
                f"## Pillar {p_num} — {pillar}",
                "",
                "| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |",
                "| ---: | :--- | :--- | :--- |",
            ]
        )
        for spec in pillar_specs:
            lines.append(
                f"| {idx} | `{spec.name}` | {spec.rationale} | {spec.anchor_text} |"
            )
            idx += 1
        lines.append("")

    return "\n".join(lines)
