"""Five queries per random table, and groups of arithmetic prompts."""
import random

NAMES = "pear peach cherry lemon apple orange mango plum lime grape melon banana walnut olive".split()
WORDS = [
    "red blue green white black yellow gray pink purple orange brown silver".split(),
    "cat dog fox bear deer wolf tiger sheep goat horse mouse bird".split(),
    "east west north south left right upper lower inner outer".split(),
    "Paris London Rome Delhi Berlin Tokyo Cairo Lima Oslo Madrid".split(),
]


def groups(split, n):
    rng = random.Random({"train": 491, "validation": 863}[split])
    for group in range(n):
        if group % 2 == 0:
            names = rng.sample(NAMES, 5)
            words = rng.sample(WORDS[(group // 2) % len(WORDS)], 5)
            numbers = rng.sample(range(21, 99), 5)
            first = ", ".join(f"{a} -> {b}" for a, b in zip(names, words))
            order = rng.sample(range(5), 5)
            second = ", ".join(f"{words[i]} -> {numbers[i]}" for i in order)
            for i in range(5):
                yield group, f"Mappings: {first}. Codes: {second}. Give only the code for {names[i]}.", words[i]
        else:
            for sub in rng.sample(range(4, 34), 5):
                m = rng.randrange(2, 8)
                if rng.randrange(2):
                    a = rng.randrange(1, sub)
                    expression = f"{a} + {sub-a}"
                else:
                    b = rng.randrange(2, 22)
                    expression = f"{sub+b} - {b}"
                yield group, f"Calculate ({expression}) times {m}. Give the final number only.", str(sub)
