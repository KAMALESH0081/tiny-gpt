"""A small, accurate knowledge base for the ``search`` tool (Phase 9).

Each ``Fact`` is a question, the query a good assistant would send to the search tool, and the
one-sentence answer the tool returns. The query is written so that it finds exactly this sentence
under the stub's rule (every content word of the query occurs in the fact; see
``agent.tools.KnowledgeBase``): ``tests/test_synth.py`` checks that for every fact, so no two facts
can shadow each other.

Only stable, uncontroversial facts are included (no "largest country by population", which changes;
no disputed capitals). The synthetic dialogues also invent fictional facts (made-up countries and
inventors) so that the model must copy what the tool returns instead of recalling it.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fact:
    question: str
    query: str
    sentence: str


CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Spain": "Madrid", "Germany": "Berlin",
    "Canada": "Ottawa", "Brazil": "Brasilia", "Australia": "Canberra", "India": "New Delhi",
    "China": "Beijing", "Russia": "Moscow", "Egypt": "Cairo", "Kenya": "Nairobi",
    "Nigeria": "Abuja", "Mexico": "Mexico City", "Argentina": "Buenos Aires", "Chile": "Santiago",
    "Peru": "Lima", "Colombia": "Bogota", "Cuba": "Havana", "United Kingdom": "London",
    "Ireland": "Dublin", "Portugal": "Lisbon", "Netherlands": "Amsterdam", "Belgium": "Brussels",
    "Switzerland": "Bern", "Austria": "Vienna", "Poland": "Warsaw", "Sweden": "Stockholm",
    "Norway": "Oslo", "Denmark": "Copenhagen", "Finland": "Helsinki", "Iceland": "Reykjavik",
    "Greece": "Athens", "Turkey": "Ankara", "Ukraine": "Kyiv", "Hungary": "Budapest",
    "Romania": "Bucharest", "Thailand": "Bangkok", "Vietnam": "Hanoi", "Indonesia": "Jakarta",
    "Philippines": "Manila", "South Korea": "Seoul", "Pakistan": "Islamabad",
    "Bangladesh": "Dhaka", "Nepal": "Kathmandu", "Iran": "Tehran", "Iraq": "Baghdad",
    "Saudi Arabia": "Riyadh", "Morocco": "Rabat", "Ethiopia": "Addis Ababa", "Ghana": "Accra",
    "New Zealand": "Wellington", "Venezuela": "Caracas", "Ecuador": "Quito",
    "Uruguay": "Montevideo", "Malaysia": "Kuala Lumpur", "Afghanistan": "Kabul",
    "Kazakhstan": "Astana", "Mongolia": "Ulaanbaatar", "Jamaica": "Kingston",
    "Tanzania": "Dodoma", "Uganda": "Kampala", "Algeria": "Algiers", "Tunisia": "Tunis",
    "Zimbabwe": "Harare", "Zambia": "Lusaka", "Senegal": "Dakar", "Czech Republic": "Prague",
    "United States": "Washington, D.C.",
}  # fmt: skip

SYMBOLS = {  # chemical symbols
    "gold": "Au", "silver": "Ag", "iron": "Fe", "sodium": "Na", "oxygen": "O", "hydrogen": "H",
    "helium": "He", "copper": "Cu", "lead": "Pb", "carbon": "C",
}  # fmt: skip

CURRENCIES = {
    "Japan": "the yen", "India": "the rupee", "Mexico": "the peso",
    "Switzerland": "the Swiss franc", "United Kingdom": "the pound sterling",
}  # fmt: skip

LANGUAGES = {"Brazil": "Portuguese", "France": "French", "Egypt": "Arabic"}

# (question, query, sentence)
_OTHER = [
    ("At what temperature does water boil?", "water boil",
     "Water boils at 100 degrees Celsius at sea level."),
    ("At what temperature does water freeze?", "water freeze",
     "Water freezes at 0 degrees Celsius."),
    ("How fast does light travel?", "speed of light",
     "The speed of light is about 299,792 kilometers per second."),
    ("What is the speed of sound?", "speed of sound",
     "The speed of sound in air is about 343 meters per second."),
    ("Which is the largest planet?", "largest planet",
     "Jupiter is the largest planet orbiting the Sun."),
    ("Which planet is closest to the Sun?", "planet closest sun",
     "Mercury is the planet closest to the Sun."),
    ("Which planet is known as the Red Planet?", "red planet", "Mars is known as the Red Planet."),
    ("How many planets are in the Solar System?", "planets solar system",
     "There are eight planets in the Solar System."),
    ("Which planet is the hottest?", "hottest planet",
     "Venus is the hottest planet, with surface temperatures around 465 degrees Celsius."),
    ("Which planet is best known for its rings?", "saturn rings",
     "Saturn is the planet best known for its rings."),
    ("What is Jupiter known for?", "jupiter great red spot",
     "Jupiter has the Great Red Spot, a giant storm."),
    ("What is the closest star to Earth?", "closest star", "The Sun is the closest star to Earth."),
    ("How old is the Earth?", "earth old", "The Earth is about 4.5 billion years old."),
    ("How long does sunlight take to reach Earth?", "light sun reach earth",
     "Light from the Sun takes about eight minutes to reach Earth."),
    ("How long does the Moon take to orbit the Earth?", "moon orbit earth",
     "The Moon orbits the Earth about every 27 days."),
    ("What is the largest ocean?", "largest ocean",
     "The Pacific Ocean is the largest ocean on Earth."),
    ("What is the tallest mountain on Earth?", "tallest mountain",
     "Mount Everest is the tallest mountain on Earth, at about 8,849 meters."),
    ("What is the highest mountain in Africa?", "highest mountain africa",
     "Mount Kilimanjaro is the highest mountain in Africa."),
    ("What is the longest river in Africa?", "longest river africa",
     "The Nile is the longest river in Africa."),
    ("What is the largest hot desert?", "largest hot desert",
     "The Sahara is the largest hot desert in the world."),
    ("What is the deepest lake in the world?", "deepest lake",
     "Lake Baikal is the deepest lake in the world."),
    ("What is the largest rainforest?", "largest rainforest",
     "The Amazon is the largest rainforest in the world."),
    ("What is the largest coral reef system?", "coral reef",
     "The Great Barrier Reef is the largest coral reef system in the world."),
    ("What is the largest country by area?", "largest country area",
     "Russia is the largest country in the world by area."),
    ("What is the smallest country in the world?", "smallest country",
     "Vatican City is the smallest country in the world."),
    ("How many continents are there?", "continents", "There are seven continents on Earth."),
    ("How many time zones does Russia have?", "russia time zones",
     "Russia spans eleven time zones."),
    ("What is the largest animal on Earth?", "largest animal",
     "The blue whale is the largest animal on Earth."),
    ("What is the fastest land animal?", "fastest land animal",
     "The cheetah is the fastest land animal."),
    ("What is the tallest animal?", "tallest animal",
     "The giraffe is the tallest animal in the world."),
    ("What do bees make?", "bee make", "Bees make honey."),
    ("How many legs does a spider have?", "spider legs", "A spider has eight legs."),
    ("How many hearts does an octopus have?", "octopus hearts", "An octopus has three hearts."),
    ("Which mammals can fly?", "mammals fly", "Bats are the only mammals that can truly fly."),
    ("What is a group of lions called?", "group of lions", "A group of lions is called a pride."),
    ("What is a baby kangaroo called?", "baby kangaroo", "A baby kangaroo is called a joey."),
    ("How many bones does an adult human have?", "bones adult human",
     "An adult human body has 206 bones."),
    ("What is the largest bone in the human body?", "largest bone",
     "The femur is the largest bone in the human body."),
    ("What is the largest organ of the human body?", "largest organ",
     "The skin is the largest organ of the human body."),
    ("How many chambers does the human heart have?", "heart chambers",
     "The human heart has four chambers."),
    ("What do plants absorb from the air?", "plants absorb",
     "Plants absorb carbon dioxide from the air."),
    ("What is the hardest natural substance?", "hardest natural substance",
     "Diamond is the hardest natural substance."),
    ("Which element has the atomic number 1?", "atomic number 1",
     "Hydrogen has the atomic number 1."),
    ("What is vitamin C found in?", "vitamin c",
     "Vitamin C is found in oranges and other citrus fruits."),
    ("How many days are in a leap year?", "leap year days", "A leap year has 366 days."),
    ("How many seconds are in an hour?", "seconds hour", "There are 3,600 seconds in an hour."),
    ("How many sides does a hexagon have?", "hexagon sides", "A hexagon has six sides."),
    ("What is pi?", "value of pi", "The value of pi is about 3.14159."),
    ("What is a dozen?", "dozen", "A dozen is twelve."),
    ("When did humans first land on the Moon?", "first moon landing",
     "Humans first landed on the Moon in 1969, during the Apollo 11 mission."),
    ("Who was the first person to walk on the Moon?", "first person walk moon",
     "Neil Armstrong was the first person to walk on the Moon in 1969."),
    ("Who was the first person in space?", "first person space",
     "Yuri Gagarin was the first person in space, in 1961."),
    ("When did World War II end?", "world war ii end", "World War II ended in 1945."),
    ("When did the Berlin Wall fall?", "berlin wall", "The Berlin Wall fell in 1989."),
    ("When did the Titanic sink?", "titanic", "The Titanic sank in 1912 after hitting an iceberg."),
    ("Who was the first president of the United States?", "first president united states",
     "George Washington was the first president of the United States."),
    ("Who wrote Romeo and Juliet?", "romeo juliet", "William Shakespeare wrote Romeo and Juliet."),
    ("Who painted the Mona Lisa?", "mona lisa", "Leonardo da Vinci painted the Mona Lisa."),
    ("Who painted The Starry Night?", "starry night",
     "Vincent van Gogh painted The Starry Night in 1889."),
    ("Who painted Guernica?", "guernica", "Pablo Picasso painted Guernica in 1937."),
    ("How many symphonies did Beethoven compose?", "beethoven symphonies",
     "Ludwig van Beethoven composed nine symphonies."),
    ("Who discovered penicillin?", "penicillin",
     "Alexander Fleming discovered penicillin in 1928."),
    ("Who developed the theory of relativity?", "theory of relativity",
     "Albert Einstein developed the theory of relativity."),
    ("Who invented the telephone?", "telephone",
     "Alexander Graham Bell invented the telephone in 1876."),
    ("Who invented the printing press?", "printing press",
     "Johannes Gutenberg invented the printing press around 1440."),
    ("Who invented the World Wide Web?", "world wide web",
     "Tim Berners-Lee invented the World Wide Web in 1989."),
    ("Who created Linux?", "linux", "Linus Torvalds created the Linux kernel in 1991."),
    ("Who created Python?", "python", "Guido van Rossum created the Python programming language."),
    ("When was the first iPhone released?", "first iphone",
     "The first iPhone was released in 2007."),
    ("Where is the Eiffel Tower?", "eiffel tower",
     "The Eiffel Tower is in Paris, France, and was completed in 1889."),
    ("Where did the Statue of Liberty come from?", "statue of liberty",
     "The Statue of Liberty was a gift from France to the United States."),
    ("How long is the Great Wall of China?", "great wall china",
     "The Great Wall of China is more than 20,000 kilometers long."),
    ("How long is a marathon?", "marathon", "A marathon is 42.195 kilometers long."),
    ("How often are the Summer Olympics held?", "summer olympics",
     "The Summer Olympic Games are held every four years."),
    ("How many players are on a soccer team?", "soccer team players",
     "A soccer team has eleven players on the field."),
    ("How many strings does a guitar have?", "guitar strings",
     "A standard guitar has six strings."),
    ("How many keys does a piano have?", "piano keys", "A standard piano has 88 keys."),
]  # fmt: skip


def _build() -> tuple[Fact, ...]:
    facts = [
        Fact(f"What is the capital of {c}?", f"capital of {c}", f"The capital of {c} is {city}.")
        for c, city in CAPITALS.items()
    ]
    facts += [
        Fact(
            f"What is the chemical symbol for {el}?",
            f"chemical symbol {el}",
            f"The chemical symbol for {el} is {sym}.",
        )
        for el, sym in SYMBOLS.items()
    ]
    facts += [
        Fact(f"What is the currency of {c}?", f"currency {c}", f"The currency of {c} is {cur}.")
        for c, cur in CURRENCIES.items()
    ]
    facts += [
        Fact(
            f"What is the official language of {c}?",
            f"official language {c}",
            f"{lang} is the official language of {c}.",
        )
        for c, lang in LANGUAGES.items()
    ]
    facts += [Fact(q, query, s) for q, query, s in _OTHER]
    return tuple(facts)


REAL_FACTS: tuple[Fact, ...] = _build()
