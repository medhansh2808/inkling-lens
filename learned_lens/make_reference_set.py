"""Write independent direct-answer and intermediate-answer checks in the public format."""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from collect_paired import MODEL_ID
from paired_tasks import FACTS, encode_aliases, format_prompt, make_tasks

DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = "January February March April May June July August September October November December".split()
FRESH_FACTS = (
    "London:United_Kingdom Washington:USA Ottawa:Canada Mexico_City:Mexico "
    "Brasilia:Brazil Buenos_Aires:Argentina Santiago:Chile Bogotá:Colombia "
    "Reykjavik:Iceland Abu_Dhabi:UAE Doha:Qatar Muscat:Oman "
    "Baghdad:Iraq Damascus:Syria Amman:Jordan Beirut:Lebanon "
    "Riyadh:Saudi_Arabia Moscow:Russia Kyiv:Ukraine Minsk:Belarus "
    "Tbilisi:Georgia Zagreb:Croatia Ljubljana:Slovenia Sofia:Bulgaria "
    "Bucharest:Romania Belgrade:Serbia Bern:Switzerland Amsterdam:Netherlands"
)


def fresh_rows(add, rng, tokenizer):
    facts = [tuple(value.replace("_", " ").split(":")) for value in FRESH_FACTS.split()]
    facts.extend(tuple(entry.split(":")) for entry in FACTS["transfer"])
    facts = [(city, country) for city, country in facts if encode_aliases(tokenizer, country)]
    rng.shuffle(facts)
    country_names = [country for _, country in facts]
    for i, (city, country) in enumerate(facts[:18]):
        prompts = (f"Which country lists {city} as its capital?",
                   f"A map puts a national capital marker on {city}. What country is marked?")
        add("factual", prompts[i % len(prompts)], country,
            [country, *rng.sample([name for name in country_names if name != country], 4)])

    calendar = [(cycle, offset, i) for cycle in (DAYS, MONTHS) for offset in (-4, -3, 3, 4)
                for i in range(len(cycle))]
    for cycle, offset, index in rng.sample(calendar, 18):
        unit = "days" if cycle is DAYS else "months"
        relation = "later" if offset > 0 else "earlier"
        hops = {3: "three", 4: "four"}[abs(offset)]
        answer = cycle[(index + offset) % len(cycle)]
        add("calendar", f"Start from {cycle[index]} and move {hops} {unit} {relation}. Where do you land?",
            answer, [answer, *rng.sample([term for term in cycle if term != answer], 4)])

    cases = [(a, b) for a in range(13, 33) for b in range(3, 12) if b != 7]
    for i, (a, b) in enumerate(rng.sample(cases, 18)):
        if i % 2:
            prompt, answer = f"A tank holds {a} liters. Add {b} liters. How many liters does it hold?", a + b
        else:
            prompt, answer = f"Evaluate {a + 22} − {b}. What integer do you get?", a + 22 - b
        decoys = [n for n in dict.fromkeys([a, b, answer - 1, answer + 1, answer + 3]) if n != answer]
        add("arithmetic-answer", prompt, str(answer), [str(n) for n in (answer, *decoys[:4])])

    for i, (a, b) in enumerate(rng.sample(cases, 12)):
        scale = rng.randint(2, 6)
        if i % 2:
            prompt = f"A workshop makes {scale} boxes holding ({a} plus {b}) pieces each. How many pieces is that?"
            subtotal = a + b
        else:
            prompt = f"Each bundle had {a} cards, but {b} were removed from every bundle. What is the total across {scale} bundles?"
            subtotal = a - b
        final = subtotal * scale
        decoys = [n for n in dict.fromkeys([final, b, subtotal - 1, subtotal + 1, subtotal + 3])
                  if n != subtotal]
        add("intermediate-arithmetic", prompt, str(subtotal),
            [str(n) for n in (subtotal, *decoys[:4])], final=str(final))

    for i, (city, country) in enumerate(rng.sample(facts, 12)):
        options = [country, *rng.sample([name for name in country_names if name != country], 4)]
        codes = dict(zip(options, rng.sample(range(11, 90), len(options)), strict=True))
        order = rng.sample(options, len(options))
        table = ", ".join(f"{name}: {codes[name]}" for name in order)
        if i % 2:
            prompt = f"A diplomat arrives from the national capital {city}. Match the diplomat to this table [{table}]. Which code applies?"
        else:
            prompt = f"The station uses codes [{table}]. A team calls from {city}, its national capital. Which code identifies the team?"
        add("intermediate-geography", prompt, country, options, final=str(codes[country]))

    labels = "granite quartz marble basalt slate chalk zinc silver gold amber copper bronze".split()
    for i in range(12):
        options = rng.sample([word for word in labels if encode_aliases(tokenizer, word)], 5)
        keys = rng.sample("A C E F G H K L M N P R S T U V X Y".split(), 5)
        codes = rng.sample(range(20, 99), 5)
        target = rng.randrange(5)
        order = list(range(5))
        rng.shuffle(order)
        registry = ", ".join(f"{keys[j]}: {options[j]}" for j in order)
        rng.shuffle(order)
        codebook = ", ".join(f"{options[j]}: {codes[j]}" for j in order)
        if i % 2:
            prompt = f"Samples have labels [{registry}] and labels have cabinet numbers [{codebook}]. Which cabinet holds sample {keys[target]}?"
        else:
            prompt = f"The cabinet list is [{codebook}]. In a separate catalog the labels are [{registry}]. Where is item {keys[target]} stored?"
        add("intermediate-lookup", prompt, options[target], options, final=str(codes[target]))


def wide_rows(add, rng, tokenizer, *, alternate=False):
    count = 30
    facts = {tuple(entry.replace("_", " ").split(":")) for entry in FRESH_FACTS.split()}
    facts.update(tuple(entry.split(":")) for fold in FACTS.values() for entry in fold)
    facts = sorted(pair for pair in facts if encode_aliases(tokenizer, pair[1]))
    capitals = [pair for pair in facts if encode_aliases(tokenizer, pair[0])]
    countries = sorted({country for _, country in facts})
    cities = sorted({city for city, _ in capitals})

    for i, (capital, country) in enumerate(rng.sample(capitals, count)):
        if i % 2:
            prompt, answer, others = f"Name the capital city of {country}.", capital, cities
        else:
            prompt, answer, others = f"Which nation recognizes {capital} as its capital?", country, countries
        if alternate:
            prompt = (f"If a map labels the capital of {country}, which city does it mark?"
                      if i % 2 else f"The atlas lists {capital} as a capital. Identify its country.")
        add("factual", prompt, answer, [answer, *rng.sample([x for x in others if x != answer], 4)])

    steps = [(cycle, index, change) for cycle in (DAYS, MONTHS) for index in range(len(cycle))
             for change in (-6, -5, -3, -1, 1, 3, 5, 6)]
    for i, (cycle, index, change) in enumerate(rng.sample(steps, count)):
        answer = cycle[(index + change) % len(cycle)]
        unit = "days" if cycle is DAYS else "months"
        direction = "before" if change < 0 else "after"
        forms = (f"What date name is {abs(change)} {unit} {direction} {cycle[index]}?",
                 f"The schedule marks {cycle[index]}. Move {abs(change)} {unit} {direction} that mark. Name the resulting entry.")
        if alternate:
            forms = (f"An appointment falls {abs(change)} {unit} {direction} {cycle[index]}. What is the resulting name?",
                     f"The reference entry is {cycle[index]}. Count {abs(change)} {unit} {direction} the reference. Give the entry reached.")
        add("calendar", forms[i % len(forms)], answer, [answer, *rng.sample([x for x in cycle if x != answer], 4)])

    def number_options(answer, alternatives):
        decoys = [n for n in dict.fromkeys((*alternatives, answer + 1, answer + 2, answer + 3, answer + 4))
                  if n != answer and 0 < n < 100 and encode_aliases(tokenizer, str(n))]
        return [str(n) for n in (answer, *decoys[:4])]

    pairs = rng.sample([(a, b) for a in range(16, 38) for b in range(3, 14)], count * 2)
    for i, (a, b) in enumerate(pairs[:count]):
        product = i % 3 == 2
        factor = b % 4 + 2
        if product:
            a = a % 12 + 4
            answer = a * factor
            text = f"A machine wraps {factor} items per parcel. There are {a} parcels. How many items are wrapped?"
        elif i % 3 == 1:
            answer = a - b
            text = f"Subtract {b} from {a}. State the resulting integer."
        else:
            answer = a + b
            text = f"How many does {a} become when increased by {b}?"
        if alternate:
            if product:
                text = f"There are {a} equal groups containing {factor} objects each. Give the total count."
            elif i % 3 == 1:
                text = f"A shelf held {a} books before {b} were borrowed. How many books are there now?"
            else:
                text = f"The counter shows {a} before a further {b} are counted. What will the counter show?"
        add("arithmetic-answer", text, str(answer), number_options(answer, (a, b, factor)))

    for i, (a, b) in enumerate(pairs[count:]):
        scale = rng.randint(2, 6)
        if i % 2:
            subtotal = a - b
            prompt = (f"There are {scale} equal shipments. Each had {a} items. "
                      f"Exactly {b} items per shipment were discarded. Give the total number still present.")
        else:
            subtotal = a + b
            prompt = f"What is the output of feeding ({a} + {b}) into a machine that multiplies by {scale}?"
        if alternate:
            if i % 2:
                prompt = (f"In each register there were {a} entries, and {b} were removed. "
                          f"What is the combined number of entries remaining in {scale} registers?")
            else:
                prompt = f"A builder assembles {scale} sets, each using ({a} + {b}) tiles. Give the full tile count."
        final = subtotal * scale
        add("intermediate-arithmetic", prompt, str(subtotal), number_options(subtotal, (a, b, final)),
            final=str(final))

    for i, (capital, country) in enumerate(rng.sample(facts, count)):
        names = [country, *rng.sample([x for x in countries if x != country], 4)]
        codes = dict(zip(names, rng.sample(range(21, 99), 5), strict=True))
        table = "; ".join(f"{name} maps to {codes[name]}" for name in rng.sample(names, 5))
        forms = (f"A conference sends a delegate from the capital city {capital}. Tags are [{table}]. Which tag fits the delegate?",
                 f"The available team numbers are [{table}]. A visitor identifies their own nation's capital as {capital}. What number will they wear?",
                 f"In the register the entries are [{table}]. Find the code for the country represented by its capital {capital}.")
        if alternate:
            reverse_table = ", ".join(f"{codes[name]} = {name}" for name in rng.sample(names, 5))
            forms = (f"Codes are listed as [{reverse_table}]. The ambassador travels from the capital {capital}. Which code is theirs?",
                     f"The country's main city is its capital, {capital}. Locate its number in [{reverse_table}].",
                     f"A team originates in {capital}, the nation's capital. The badge registry is [{reverse_table}]. What number is on its badge?")
        add("intermediate-geography", forms[i % len(forms)], country, names, final=str(codes[country]))

    words = ("reef oak aspen coral maple beach canyon cliff cedar willow pebble dune harbor "
             "mercury saturn venus neptune pebble jade emerald pearl ruby opal ivory teak "
             "marble pine nickel copper zinc silver bronze flint steel alloy quartz basalt").split()
    labels = sorted({word for word in words if encode_aliases(tokenizer, word)})
    for i in range(count):
        names = rng.sample(labels, 5)
        keys = rng.sample("A B D E F G H J K M N P R S T U W X Y Z".split(), 5)
        codes = rng.sample(range(21, 99), 5)
        codes[1] = codes[0]
        pick = i % 2
        registry = "; ".join(f"{keys[j]} uses {names[j]}" for j in rng.sample(range(5), 5))
        sheet = "; ".join(f"{names[j]} goes to {codes[j]}" for j in rng.sample(range(5), 5))
        forms = (f"At the depot the slot book is [{sheet}]. The parcel tags are [{registry}]. Which slot takes {keys[pick]}?",
                 f"The scooters are tagged [{registry}]. Their parking spots are listed as [{sheet}]. Where should scooter {keys[pick]} park?",
                 f"The guide assigns badges [{registry}] and room numbers [{sheet}]. State the room assigned to {keys[pick]}.")
        if alternate:
            registry = ", ".join(f"{names[j]} labels {keys[j]}" for j in rng.sample(range(5), 5))
            sheet = ", ".join(f"{codes[j]} houses {names[j]}" for j in rng.sample(range(5), 5))
            forms = (f"The sample directory reads [{registry}]. The storage directory reads [{sheet}]. Which number stores {keys[pick]}?",
                     f"Bench locations follow [{sheet}]. Work tags follow [{registry}]. Give the bench that receives {keys[pick]}.",
                     f"In the lab, records [{registry}] identify each packet. Numbers are assigned here [{sheet}]. Which number is assigned to {keys[pick]}?")
        add("intermediate-lookup", forms[i % len(forms)], names[pick], names, final=str(codes[pick]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("split", choices=("dev", "confirmation", "fresh", "wide", "audit"))
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    seed = {"dev": 50934, "confirmation": 51339, "fresh": 760631, "wide": 541809, "audit": 282177}[args.split]
    rng = random.Random(seed)
    rows = []

    def add(family, prompt, answer, options, *, final=None):
        if answer not in options or len(set(options)) != 5 or not all(encode_aliases(tokenizer, x) for x in options):
            raise ValueError(f"Invalid single-token options for {family}: {options}")
        options = list(options)
        rng.shuffle(options)
        if not prompt.startswith("<|message_system|>"):
            prompt = format_prompt(prompt, True)
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        rows.append({"id": f"{args.split}-{len(rows):03d}", "family": family, "model_input": prompt,
                     "read_position": len(ids) - 1, "read_token": tokenizer.decode(ids[-1:]),
                     "options": options, "intermediate": answer, "answer": final or answer,
                     "task_type": "find the intermediate concept" if final else "answer in one token", "rules": ""})

    if args.split == "fresh":
        fresh_rows(add, rng, tokenizer)
    elif args.split in ("wide", "audit"):
        wide_rows(add, rng, tokenizer, alternate=args.split == "audit")
    else:
        reference_rows(add, rng, tokenizer, args.split, seed)

    args.output.mkdir(parents=True, exist_ok=True)
    public = {"id", "model_input", "read_position", "read_token"}
    files = {"questions.jsonl": [{key: value for key, value in row.items() if key in public} for row in rows],
             "truth.jsonl": rows}
    for name, records in files.items():
        path = args.output / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records))
    print(f"Wrote {len(rows)} {args.split} questions", flush=True)


def reference_rows(add, rng, tokenizer, split, seed):
    facts = FACTS["train"] if split == "dev" else FACTS["dev"] + FACTS["transfer"]
    facts = [(city, country) for item in facts for city, country in [item.split(":")]
             if encode_aliases(tokenizer, country)]
    count = 16
    for city, country in facts[:count]:
        options = [country, *rng.sample([other for _, other in facts if other != country], 4)]
        add("factual", f"{city} is the capital of which country? Answer in one word.", country, options)

    calendar = [(cycle, offset, i) for cycle in (DAYS, MONTHS) for offset in (-2, -1, 1, 2)
                for i in range(len(cycle))
                if (cycle[i], offset) not in {("Friday", 1), ("Sunday", -1), ("June", 1)}]
    fold = 0 if split == "dev" else 1
    calendar = calendar[fold::2]
    rng.shuffle(calendar)
    for cycle, offset, index in calendar[:count]:
        relation = "after" if offset > 0 else "before"
        unit = "day" if cycle is DAYS else "month"
        distance = f"the {unit}" if abs(offset) == 1 else f"two {unit}s"
        answer = cycle[(index + offset) % len(cycle)]
        options = [answer, *rng.sample([v for v in cycle if v != answer], 4)]
        add("calendar", f"What comes {distance} {relation} {cycle[index]}? Answer in one word.", answer, options)

    pairs = [(a, b) for a in range(11, 31) for b in range(2, 10) if (a + b) % 2 == fold]
    for i, (a, b) in enumerate(rng.sample(pairs, count)):
        operation = "+" if (i + seed) % 2 else "-"
        answer = a + b if operation == "+" else a - b
        distractors = [v for v in dict.fromkeys((a, b, answer - 1, answer + 1, answer + 2, answer + 3)) if v != answer]
        add("arithmetic-answer", f"What is {a} {operation} {b}? Answer with the number only.",
            str(answer), [str(v) for v in (answer, *distractors[:4])])

    source = "dev" if split == "dev" else "transfer"
    intermediates = make_tasks(tokenizer, source, 6, seed=seed)
    for family in ("arithmetic", "geography", "lookup"):
        examples = [row for row in intermediates if row["family"] == family]
        for row in rng.sample(examples, 6):
            add(f"intermediate-{family}", row["model_input"], row["intermediate"], row["options"], final=row["answer"])

if __name__ == "__main__":
    main()
