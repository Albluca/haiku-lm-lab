# `haiku-lm-lab` 100-Theme Semantic Taxonomy (`v3-multitheme`)

This document defines the **100 curated themes** used to multi-label the `haiku-lm-lab`
pretraining and SFT corpora (**371,304** pretraining haikus + **22,099** strict 5-7-5 SFT haikus).

## Design Principles

- **50 / 50 Balance:** Pillars 1–5 (50 themes) cover classical haiku *kigo* (seasons, landscapes, flora, fauna, sky); Pillars 6–10 (50 themes) cover human, emotional, domestic, urban, modern, and reflective themes common in English corpora (`taucris/haiku_333K`, `statworx/haiku`, `davanstrien/haiku_prompts`).
- **Semantic Tagging (`BAAI/bge-base-en-v1.5`):** Instead of using literal longest words from a poem (which creates a lexical copy-shortcut), each haiku is encoded with a 109M bi-encoder and compared against the 100 normalized theme anchor descriptions (~3–4 min / ~0.5 CU on Colab L4).
- **Adaptive Multi-Theme Policy (1–3 themes):** Keep top-1 if cosine similarity `>= 0.48`, plus up to 2 secondary themes if `>= 0.52` and within `0.06` of top-1.
- **Deterministic CPU Fallback:** On CPU-only environments or unit tests without a GPU, `haiku_lab.themes.tag_haikus(..., mode='auto')` falls back cleanly to curated keyword/stem matching + corpus-IDF keywords (fit strictly on the training split to prevent leakage).
- **Dynamic Multi-View Training (NB01–NB04):** Each epoch samples 1 prompt view per haiku (`45%` single semantic theme, `25%` two-theme pair, `15%` concrete keyword, `15%` unconditional dropout) with `+0%` extra GPU steps.

## Pillar 1 — Seasons & Weather

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 1 | `spring` | Core haiku seasonal anchor (kigo) for rebirth, thawing, and fresh growth. | A poem about spring season, thawing snow, fresh green buds, renewal, and mild April breeze. |
| 2 | `summer` | Captures heat, long daylight, cicadas, and vibrant high-season imagery. | A poem about hot summer days, long daylight, humid air, cicadas, shade, and bright July warmth. |
| 3 | `autumn` | One of the highest-frequency haiku seasons (harvest, crisp air, change). | A poem about autumn and fall season, crisp October air, harvest moon, amber tones, and cooling days. |
| 4 | `winter` | Essential seasonal anchor for cold, stillness, and stark minimal imagery. | A poem about cold winter season, freezing winds, bare branches, short gray days, and stark stillness. |
| 5 | `rain` | Ubiquitous poetic motif bridging weather, sound, and mood across both corpora. | A poem about rainfall, raindrops tapping roofs and glass, drizzle, puddles, wet streets, and umbrellas. |
| 6 | `snow & frost` | Distinguishes frozen precipitation/ice imagery from general winter mood. | A poem about falling snowflakes, white frost on windowpanes, icicles, blizzards, and frozen ground. |
| 7 | `wind` | Captures motion, breeze, gusts, and invisible force acting on nature. | A poem about blowing wind, gentle breeze, rushing gusts, gale force, and invisible movement across air. |
| 8 | `storms & thunder` | High-energy weather contrast (lightning, tempests) distinct from gentle rain. | A poem about thunderstorms, flashing lightning, rumbling thunder, dark squalls, and fierce tempests. |
| 9 | `fog & mist` | Classic atmospheric haiku imagery expressing mystery, haze, and soft edges. | A poem about thick fog, morning mist, drifting haze, veiled horizons, and soft blurred silhouettes. |
| 10 | `sunshine & warmth` | Captures bright sunbeams, midday heat, and golden light across seasons. | A poem about bright sunshine, warm golden sunbeams, midday glow, sunlit warmth, and clear blue skies. |

## Pillar 2 — Landscapes & Water

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 11 | `ocean & waves` | Major coastal/marine motif (tides, surf, salt air) common in prompts and corpora. | A poem about the vast ocean, rolling waves, salt sea spray, crashing surf, and rising tides. |
| 12 | `rivers & streams` | Flowing-water imagery symbolizing movement, current, and continuity. | A poem about flowing rivers, babbling brooks, mountain streams, rushing currents, and smooth pebbles. |
| 13 | `lakes & ponds` | Still-water reflections (the canonical Bashō frog-pond haiku setting). | A poem about calm lakes, quiet garden ponds, glassy still water, ripples, and mirrored reflections. |
| 14 | `mountains` | Iconic vertical landscape motif (peaks, ridges, valleys, elevation). | A poem about towering mountains, snowy peaks, steep ridges, deep valleys, cliffs, and high alpine air. |
| 15 | `forests & woods` | Deep woodland settings (trails, canopy, shade) distinct from single trees. | A poem about deep forests, quiet woods, shaded canopy trails, woodland silence, and towering timber. |
| 16 | `deserts` | Arid landscapes (sand, dunes, vast silence) present in modern prompt sets. | A poem about arid deserts, shifting sand dunes, dry cactus heat, oasis stillness, and vast silence. |
| 17 | `fields & meadows` | Open pastoral landscapes (plains, hills, farmland, horizons). | A poem about open fields, green meadows, rolling hills, pastures, wheat farmland, and wide horizons. |
| 18 | `islands & coasts` | Shorelines, beaches, cliffs, and lighthouses bridging land and sea. | A poem about sandy beaches, rocky shorelines, distant islands, sea cliffs, lighthouses, and harbors. |
| 19 | `waterfalls` | Dynamic cascading water imagery distinct from calm ponds and wide oceans. | A poem about roaring waterfalls, cascading silver water, plunging spray, and misty rocky pools. |
| 20 | `caves & stone` | Rocks, boulders, pebbles, and earth textures common in zen/nature haikus. | A poem about dark caves, solid stone, smooth river rocks, boulders, pebbles, and ancient earth. |

## Pillar 3 — Flora & Botanical Life

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 21 | `cherry blossoms` | Iconic traditional haiku emblem (sakura) of fleeting beauty and spring. | A poem about delicate pink cherry blossoms, sakura petals drifting in spring wind, and fleeting bloom. |
| 22 | `flowers & petals` | General floral imagery (roses, lilies, lotus, blooming petals) beyond sakura. | A poem about blooming flowers, soft petals, roses, lilies, lotus blossoms, sunflowers, and sweet scent. |
| 23 | `trees & branches` | Individual trees (willows, oaks, maples, roots, boughs) as focal subjects. | A poem about tall trees, swaying branches, weeping willows, sturdy oaks, maples, bark, and gnarled trunks. |
| 24 | `fallen leaves` | Specific seasonal imagery of drifting, crimson, and decaying foliage. | A poem about crimson and gold fallen leaves drifting to the ground, dry foliage, and rustling piles. |
| 25 | `grass & moss` | Ground-level green textures (dew on grass, mossy stones, ferns). | A poem about soft green grass, velvet moss on old stones, ferns, blades sparkling with morning dew. |
| 26 | `gardens` | Cultivated nature (courtyards, zen rock gardens, backyard beds, hedges). | A poem about tranquil gardens, cultivated flower beds, stone courtyards, zen rock paths, and hedges. |
| 27 | `bamboo` | Classic East Asian poetic plant representing resilience, hollowness, and wind. | A poem about hollow green bamboo stalks bending gracefully in the wind and rustling quiet groves. |
| 28 | `pine & evergreens` | Winter-enduring conifers (pine needles, cedar) contrasting deciduous trees. | A poem about evergreen pine trees, cedar scents, sharp pine needles, cones, and steadfast green in snow. |
| 29 | `seeds & roots` | Underground/germination imagery symbolizing hidden potential and growth. | A poem about tiny seeds buried in soil, deep roots gripping dark earth, sprouting shoots, and hidden growth. |
| 30 | `wildflowers & weeds` | Untamed roadside flora (dandelions, clover, thistles) in everyday poetry. | A poem about wild roadside flowers, dandelions blowing in breeze, clover, thistles, and untamed growth. |

## Pillar 4 — Fauna & Creatures

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 31 | `birds & flight` | One of the most frequent haiku subjects (sparrows, crows, cranes, wings). | A poem about birds soaring on open wings, sparrows, crows, cranes, robins, feathers, and morning birdsong. |
| 32 | `cats` | Extremely common domestic/internet-era haiku subject in haiku_333K and prompts. | A poem about domestic or stray cats, purring kittens, curled tails, warm naps, whiskers, and soft paws. |
| 33 | `dogs` | High-frequency companion animal topic distinct from feline imagery. | A poem about loyal dogs, playful puppies, wagging tails, barking greetings, wet noses, and walks. |
| 34 | `insects & fireflies` | Classic small-scale haiku life (crickets, cicadas, bees, glowing fireflies). | A poem about tiny insects, glowing fireflies at night, chirping crickets, humming bees, ants, and cicadas. |
| 35 | `butterflies & moths` | Delicate winged transformation imagery widely used in short poetry. | A poem about fluttering butterflies, painted wings, cocoons, transformation, and delicate night moths. |
| 36 | `fish & sea life` | Aquatic creatures (koi, whales, crabs, coral) distinct from ocean scenery. | A poem about swimming fish, bright koi in ponds, whales, dolphins, crabs, coral reefs, and aquatic life. |
| 37 | `frogs & amphibians` | Iconic haiku archetype (ponds, leaping frogs, croaking at dusk). | A poem about frogs leaping into still ponds, tadpoles, green toads, splashing water, and dusk croaking. |
| 38 | `deer & wildlife` | Forest/wild mammals (deer, foxes, bears, rabbits) in outdoor encounters. | A poem about forest wildlife, gentle deer, shy foxes, squirrels, rabbits, bears, and wild woodland creatures. |
| 39 | `spiders & webs` | Dew-covered webs and patience — a staple miniature nature observation. | A poem about spiders spinning silk webs, fragile dew-beaded geometry, corners, and quiet patience. |
| 40 | `wolves & predators` | Wild intensity (wolves, owls, hawks, lions) distinct from gentle fauna. | A poem about fierce wild predators, howling wolves, silent hunting owls, tigers, lions, and sharp claws. |

## Pillar 5 — Sky, Light & Cosmos

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 41 | `dawn & sunrise` | First light, morning sky, and waking world — frequent haiku time-of-day anchor. | A poem about early dawn, pink sunrise light, daybreak, awakening birds, rooster calls, and fresh morning. |
| 42 | `dusk & sunset` | Twilight, fading light, and amber skies bridging day into night. | A poem about amber sunset, purple twilight, dusk falling, evening horizon, and fading golden daylight. |
| 43 | `night` | Darkness, midnight quiet, and nocturnal atmosphere beyond moon/stars alone. | A poem about dark midnight, quiet nocturnal hours, deep blackness, sleeping world, and night air. |
| 44 | `moonlight` | Central traditional haiku symbol (tsuki) for reflection and silver light. | A poem about glowing silver moonlight, full moon, crescent moon, lunar reflections, and pale night glow. |
| 45 | `stars & constellations` | Night-sky expanse, stargazing, galaxies, and cosmic scale. | A poem about twinkling stars, stargazing, constellations, milky way, meteor showers, and sparkling sky. |
| 46 | `clouds` | Drifting sky forms and shifting weather light common across all seasons. | A poem about drifting white clouds, towering cumulus, gray overcast skies, and shifting shapes overhead. |
| 47 | `shadows & silhouettes` | Contrast between light and dark shapes — quintessential visual haiku craft. | A poem about long shadows, stark silhouettes, interplay of light and dark, shade, and fading outlines. |
| 48 | `eclipse & cosmos` | Space, planets, comets, and astronomical awe common in modern prompts. | A poem about solar eclipse, planets, deep outer space, orbits, astronauts, void, and cosmic wonder. |
| 49 | `rainbows` | Post-storm color and fleeting optical phenomena. | A poem about bright rainbows arcing after rain, prism colors, fleeting spectral light across wet sky. |
| 50 | `fire & candlelight` | Warm artificial/elemental glow (campfires, embers, lanterns, hearths). | A poem about warm flickering candlelight, campfires, glowing embers, paper lanterns, sparks, and flame. |

## Pillar 6 — Emotions & Inner Life

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 51 | `solitude` | Quiet aloneness and introspection — the defining emotional register of haiku. | A poem about solitude, being alone, quiet isolation, single footsteps, and solitary introspection. |
| 52 | `joy & gratitude` | Uplifting happiness, laughter, and simple appreciation of small moments. | A poem about pure joy, smiles, laughter, happiness, celebration, warmth, and simple gratitude. |
| 53 | `melancholy & grief` | Sadness, mourning, tears, and quiet heaviness prominent in modern haikus. | A poem about deep sadness, tears, weeping, sorrow, mourning loss, and quiet melancholy heaviness. |
| 54 | `hope & renewal` | Resilience, new beginnings, and quiet optimism after hardship. | A poem about quiet hope, resilience, healing, rising again, faith in tomorrow, and fresh beginnings. |
| 55 | `anxiety & fear` | Worry, dread, and restlessness — frequent in contemporary haiku_333K rows. | A poem about anxiety, racing thoughts, fear, panic, trembling worry, dread, and restless unease. |
| 56 | `peace & stillness` | Calm, serenity, and meditative balance distinct from loneliness. | A poem about serene peace, deep calm, tranquility, harmony, gentle breath, and unhurried stillness. |
| 57 | `anger & conflict` | Frustration, tension, and sharp emotion present in unfiltered modern corpora. | A poem about anger, rage, shouting, bitter arguments, fury, tension, and burning frustration. |
| 58 | `wonder & awe` | Curiosity, astonishment, and reverence before beauty or scale. | A poem about childlike wonder, breathless awe, mystery, astonishment, magic, and marveling at beauty. |
| 59 | `longing & nostalgia` | Yearning for distant places, people, or bygone days (mono no aware). | A poem about longing, yearning, nostalgia, homesickness, wistful memories, and missing bygone days. |
| 60 | `humor & irony` | Playful wit, sarcasm, and punchlines abundant in web-scraped English haikus. | A poem about funny jokes, playful sarcasm, irony, quirky punchlines, silly mishaps, and dry wit. |

## Pillar 7 — Relationships & Humanity

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 61 | `romantic love` | Affection, devotion, kisses, and intimacy — top human theme in statworx/haiku. | A poem about romantic love, kisses, lovers holding hands, warm embraces, devotion, and tender hearts. |
| 62 | `heartbreak` | Breakups, unrequited love, and emotional distance (distinct from general grief). | A poem about heartbreak, broken promises, breakups, unrequited love, betrayal, and empty beds. |
| 63 | `friendship` | Companionship, shared laughter, and loyal bonds outside romance. | A poem about loyal friendship, trusted companions, shared jokes, supportive hugs, and lasting bonds. |
| 64 | `family & home` | Parents, siblings, warmth of home, and domestic belonging. | A poem about family, mother, father, siblings, grandparents, cozy home warmth, and domestic belonging. |
| 65 | `childhood` | Innocence, play, playgrounds, and youth remembered or observed. | A poem about childhood innocence, playgrounds, swings, toys, scraped knees, summer games, and youth. |
| 66 | `aging & wisdom` | Gray hair, wrinkles, maturity, and lived perspective. | A poem about growing old, silver hair, wrinkles, steady patience, life lessons, and quiet earned wisdom. |
| 67 | `strangers & crowds` | Passing faces, shared human spaces, and anonymity in public life. | A poem about passing strangers, busy crowds, anonymous faces, overheard voices, and shared public spaces. |
| 68 | `parting & farewell` | Goodbyes, departures, and bittersweet thresholds. | A poem about saying goodbye, bittersweet farewells, departures, waving hands, and parting ways. |
| 69 | `empathy & kindness` | Compassion, gentle help, and quiet human warmth. | A poem about gentle kindness, empathy, lending a hand, mercy, forgiveness, and comforting warmth. |
| 70 | `identity & self` | Mirrors, self-discovery, masks, and personal growth. | A poem about personal identity, looking in the mirror, wearing masks, self-discovery, and authenticity. |

## Pillar 8 — Daily Life, Food & Home

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 71 | `coffee & tea` | One of the single most requested modern haiku prompt topics (steam, mugs, rituals). | A poem about hot coffee, fragrant green tea, steaming mugs, espresso, porcelain teacups, and cozy sips. |
| 72 | `cooking & bread` | Kitchen warmth, baking, aromas, and culinary craft. | A poem about kitchen cooking, baking warm bread, ovens, spices, simmering soup, and homemade aromas. |
| 73 | `meals & feasts` | Dining, fruit, wine, sweets, and shared tables beyond morning drinks. | A poem about shared meals, ripe fruit, wine, dinner tables, desserts, ramen, and savory feasts. |
| 74 | `sleep & dreams` | Rest, insomnia, pillows, and surreal dreamscapes. | A poem about deep sleep, vivid dreams, nightmares, soft pillows, heavy eyelids, and drifting unconsciousness. |
| 75 | `morning routines` | Alarm clocks, waking up, stretching, and starting the day. | A poem about waking up, alarm clocks, snooze buttons, brushing teeth, stretching, and starting the day. |
| 76 | `books & reading` | Libraries, turning pages, ink, and quiet study — popular prompt domain. | A poem about reading books, turning dusty pages, quiet libraries, bookmarks, stories, and paper scent. |
| 77 | `windows & doorways` | Thresholds framing the outside world from indoors (very common haiku trope). | A poem about looking through windows, open doorways, thresholds, curtains, porches, and frames of light. |
| 78 | `rainy days indoors` | Cozy blankets, shelter, and indoor refuge while weather passes outside. | A poem about staying cozy indoors during rain, soft blankets, shelter, fireplace warmth, and dry refuge. |
| 79 | `clothing & fabrics` | Coats, scarves, shoes, laundry, and tactile everyday garments. | A poem about coats, wool scarves, worn shoes, laundry lines, silk sleeves, hats, and woven textiles. |
| 80 | `cleaning & chores` | Sweeping, dishes, errands, and finding mindfulness in mundane tasks. | A poem about sweeping floors, washing dishes, dusting shelves, tidying rooms, and calm everyday chores. |

## Pillar 9 — City, Work & Technology

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 81 | `city streets` | Neon lights, alleys, skylines, and sidewalks — core urban haiku setting. | A poem about bustling city streets, neon signs, glowing alleys, skyscrapers, sidewalks, and urban nights. |
| 82 | `commuting & trains` | Subways, buses, stations, and rhythmic transit imagery. | A poem about commuter trains, subway platforms, buses, railway tracks, tickets, and daily transit. |
| 83 | `work & burnout` | Offices, Mondays, deadlines, and workplace exhaustion (huge in haiku_333K). | A poem about office work, boring meetings, tight deadlines, bosses, overtime, stress, and job burnout. |
| 84 | `money & ambition` | Wealth, hustle, bills, and striving in modern society. | A poem about money, wealth, paying bills, debt, career hustle, greed, coins, and chasing success. |
| 85 | `screens & internet` | Phones, scrolling, notifications, and digital distraction. | A poem about glowing phone screens, scrolling social media, wifi, notifications, memes, and digital life. |
| 86 | `artificial intelligence` | Algorithms, robots, code, and human-AI reflection (frequent in modern prompts). | A poem about artificial intelligence, robots, algorithms, neural networks, code, silicon, and digital minds. |
| 87 | `machines & industry` | Engines, gears, factories, and mechanical rhythms. | A poem about engines, turning gears, steel factories, pistons, steam locomotives, and industrial power. |
| 88 | `bridges & architecture` | Towers, stone arches, ruins, and human-built landmarks. | A poem about stone bridges, high towers, arches, cathedrals, crumbling ruins, temples, and architecture. |
| 89 | `traffic & noise` | Sirens, horns, rush hour, and urban sensory overload. | A poem about heavy car traffic, honking horns, wailing sirens, headlights, exhaust, and loud city noise. |
| 90 | `school & learning` | Classrooms, exams, study, and curiosity in education. | A poem about classrooms, homework, exams, teachers, chalkboards, graduation, study, and learning. |

## Pillar 10 — Time, Art, Myth & Reflection

| # | Theme | Why It Was Selected | Semantic Anchor (`bge-base-en-v1.5`) |
| ---: | :--- | :--- | :--- |
| 91 | `passage of time` | Clocks, ticking seconds, hourglasses, and fleeting moments. | A poem about the passage of time, ticking clocks, hourglasses, fleeting seconds, calendars, and seasons turning. |
| 92 | `memory` | Echoes, photographs, keepsakes, and what lingers in the mind. | A poem about fading memories, old photographs, echoes of the past, keepsakes, forgetting, and recollection. |
| 93 | `mortality & impermanence` | Transience, ashes, fading bloom — the philosophical heart of classical haiku. | A poem about death, mortality, graves, ashes, fading life, impermanence, and everything passing away. |
| 94 | `silence` | Pauses, quietude, and unspoken space between sounds. | A poem about profound silence, hush, unspoken words, pauses between sounds, muteness, and quiet air. |
| 95 | `music & song` | Melodies, instruments, rhythm, and singing. | A poem about music, melodies, singing voices, guitars, pianos, violins, drums, jazz, and rhythmic sound. |
| 96 | `painting & visual art` | Brushstrokes, ink, canvas, color, and sculpture. | A poem about painting, wet ink brushstrokes, canvas, watercolor, sculpture, museums, and vibrant color. |
| 97 | `writing & poetry` | Pens, blank pages, verse, and the act of crafting words. | A poem about writing poetry, blank pages, pens, words, metaphors, counting syllables, and literary craft. |
| 98 | `travel & journeys` | Open roads, wandering, maps, airports, and distant horizons. | A poem about travel, open roads, wandering paths, suitcases, maps, airplanes, and distant horizons. |
| 99 | `myth & folklore` | Ghosts, dragons, legends, magic, and fantasy motifs in modern prompts. | A poem about myths, legends, ghosts, spirits, dragons, fairies, witches, magic spells, and ancient folklore. |
| 100 | `spirituality & zen` | Temples, bells, meditation, breath, and mindful presence. | A poem about zen meditation, temple bells, prayer, incense smoke, breath, mindfulness, and inner enlightenment. |
