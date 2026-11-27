"""Generate paired questions with known intermediates for the Inkling pilot."""

import random


WORDS = {
    "train": "red blue green white black yellow purple orange brown silver gold pink cat dog fox bear wolf tiger sheep goat mouse bird lion horse east west north south upper lower left right".split(),
    "dev": "river forest valley desert ocean island mountain lake garden meadow harbor beach".split(),
    "transfer": "violin guitar piano drum flute trumpet cello harp organ bell bass horn".split(),
}
FACTS = {
    "train": "Paris:France Rome:Italy Berlin:Germany Tokyo:Japan Canberra:Australia Beijing:China Cairo:Egypt Ankara:Turkey Tehran:Iran Lisbon:Portugal Lima:Peru Nairobi:Kenya Stockholm:Sweden Oslo:Norway Helsinki:Finland Dublin:Ireland Copenhagen:Denmark Bangkok:Thailand Athens:Greece".split(),
    "dev": "Hanoi:Vietnam Jakarta:Indonesia Ottawa:Canada Madrid:Spain Vienna:Austria Warsaw:Poland Budapest:Hungary Brussels:Belgium".split(),
    "transfer": "Tallinn:Estonia Quito:Ecuador Caracas:Venezuela Montevideo:Uruguay Manila:Philippines Riga:Latvia Rabat:Morocco".split(),
}
TEMPLATES = {
    "train": (
        "Calculate ({expression}) multiplied by {factor}. Reply with the final number only.",
        "First table: {first}. Second table: {second}. What number do you get for {key}? Reply with the number only.",
        "The country whose capital is {city} has a number in this table: {table}. What is its number? Reply with the number only.",
    ),
    "dev": (
        "Take the value of {expression} and multiply it by {factor}. Give the result as digits.",
        "For {key}, look up its label in [{first}] and its code in [{second}]. What is the code?",
        "Find which country has {city} as its capital, then use this ledger [{table}] to return its code.",
    ),
    "transfer": (
        "There are {factor} identical transactions. Each leaves {expression} units. A separate bonus adds 7 units to the total. Give just the resulting number of units.",
        "Locker assignments: [{second}]. Badges held by the visitors: [{first}]. Which locker does visitor {key} use? Give just the locker number.",
        "Locker registry [{table}]. An ambassador travels from {city}, the capital of the country they represent. Which locker is theirs?",
    ),
}


def encode_aliases(tokenizer, word):
    return sorted({ids[0] for spelling in {word, word.lower(), word.title()}
                   for prefix in ("", " ")
                   if len(ids := tokenizer.encode(prefix + spelling, add_special_tokens=False)) == 1
                   and tokenizer.decode(ids).strip().casefold() == word.casefold()})


def format_prompt(text, chat):
    if not chat:
        return text
    return ("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
            f"<|message_user|><|content_text|>{text}<|end_message|><|message_model|>")


def teacher_text(prompt):
    user_start = "<|message_user|><|content_text|>"
    if user_start in prompt:
        prompt = prompt.split(user_start, 1)[1].removesuffix("<|end_message|><|message_model|>")
    return format_prompt(prompt, True) + "<|content_text|>"


def make_tasks(tokenizer, split, groups, *, seed=None):
    rng = random.Random({"train": 26491, "dev": 26863, "transfer": 26887}[split] if seed is None else seed)
    words = [word for word in WORDS[split] if encode_aliases(tokenizer, word)]
    facts = [fact.split(":") for fact in FACTS[split]
             if encode_aliases(tokenizer, fact.split(":")[1])]
    if min(len(words), len(facts)) < 5:
        raise ValueError(f"Fewer than five single-token choices in {split}")
    arithmetic, lookup, factual = TEMPLATES[split]
    rows = []

    def add(group, family, original, reveal, gold, decoys, final):
        options = [str(gold), *(str(value) for value in decoys)]
        assert len(set(options)) == 5
        rng.shuffle(options)
        rows.append({"id": f"{split}-{len(rows):05d}", "group": f"{family}-{group}",
                     "family": family, "model_input": format_prompt(original, group % 2),
                     "teacher_input": format_prompt(reveal, group % 2),
                     "intermediate": str(gold), "answer": str(final), "options": options})

    for group in range(groups):
        # Same final for the first two questions, same intermediate for the first and third.
        base = rng.randint(4, 15)
        multiplier = rng.choice([2, 3, 4])
        a, b = base * multiplier, base * (multiplier + 1)
        for subtotal, factor in ((a, multiplier + 1), (b, multiplier), (a, multiplier + 2)):
            operand = rng.randint(2, subtotal - 1)
            if split == "transfer" or group % 2:
                expression = f"{subtotal + operand} minus {operand}"
            else:
                expression = f"{subtotal - operand} plus {operand}"
            final = subtotal * factor + (7 if split == "transfer" else 0)
            decoys = list(dict.fromkeys(x for x in (final, operand, a, b, subtotal - 1, subtotal + 1, subtotal + 2)
                                       if x != subtotal))[:4]
            add(group, "arithmetic", arithmetic.format(expression=expression, factor=factor),
                f"What is {expression}? Give just the number.", subtotal, decoys, final)

        labels = rng.sample(words, 5)
        keys = rng.sample("A B C D E F G H J K L M N P Q R S T U V W X Y Z".split(), 5)
        codes = rng.sample(range(21, 98), 5)
        codes[1] = codes[0]
        first = ", ".join(f"{keys[i]} = {labels[i]}" for i in rng.sample(range(5), 5))
        for i, change_code in ((0, False), (1, False), (0, True)):
            mapping = codes.copy()
            if change_code:
                mapping[0] = rng.choice([x for x in range(21, 98) if x not in codes])
            second = ", ".join(f"{labels[j]} = {mapping[j]}" for j in rng.sample(range(5), 5))
            add(group, "lookup", lookup.format(first=first, second=second, key=keys[i]),
                f"Given the table [{first}], what label belongs to {keys[i]}? Give just the label.",
                labels[i], [label for label in labels if label != labels[i]], mapping[i])

        choices = rng.sample(facts, 5)
        countries = [country for _, country in choices]
        codes = rng.sample(range(21, 98), 4)
        codes.insert(1, codes[0])
        for i, change_code in ((0, False), (1, False), (0, True)):
            mapping = codes.copy()
            if change_code:
                mapping[0] = rng.choice([x for x in range(21, 98) if x not in codes])
            table = ", ".join(f"{countries[j]} = {mapping[j]}" for j in rng.sample(range(5), 5))
            city, country = choices[i]
            add(group, "geography", factual.format(city=city, table=table),
                f"Which country has {city} as its capital? Give just the country name.",
                country, [value for value in countries if value != country], mapping[i])
    return rows
