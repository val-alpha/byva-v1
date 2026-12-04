#!/usr/bin/env python3
"""BYVA-owned SFT chat dataset generator (deterministic, stdlib-only).

First conversational-SFT dataset for byva. Design decisions recorded in
the generator docstring itself (a full D-entry can reference it):

- Flatten v1: multi-turn examples are flattened into the existing single
  prompt/response schema. Previous turns are embedded in the prompt as
  ``User: ...`` / ``byva: ...`` lines followed by the final ``User: ...``
  question; the response is the final assistant turn. No schema change to
  ``crates/trainer/src/sft.rs`` and no trainer changes required.
- 100% BYVA-owned: stdlib only, no downloads, no third-party datasets.
  Every wordlist, template, and sentence is written for byva; all facts
  used in examples are computed in code or are stable common knowledge
  written by hand (never scraped).

Composition (bilingual id/en, 11 categories):
- small_talk, identity_capabilities, definitions, counting, refusal:
  explicit hand-written template pairs,
- sentence_word: owned word -> owned example-sentence pairs,
- translation: owned id/en dictionary, both directions,
- list3_colors: 200 unique 3-color subsets drawn with random.Random(SEED),
  each subset in both languages,
- followup_arithmetic: 120 unique (a, b, c) draws (gate probe pairs
  excluded, keeping the 8-check gate panel held-out),
- followup_list / followup_translation / followup_unknown: context
  carry-over drills (list recall, dictionary chaining, honest refusal).

Style rule: responses are 1-3 short sentences, sized for a small model
and a 1024-token context. Refusal examples teach byva to say it does not
know instead of hallucinating.

Every line carries ``id = sha256(canonical_text)[:16]`` where
``canonical_text`` mirrors ``crates/trainer/src/sft.rs`` exactly:
NFC(prompt) + "\\\\n" + NFC(response). Output is sorted by id; the
per-category held-out slice (every 10th row by id) keeps a probe set
aside. A manifest records counts and hashes.

Usage::

    python3 training/generate_sft_chat_v1.py --out-dir /tmp/byva_sft_chat_v1

Outputs ``train.jsonl``, ``heldout.jsonl``, and ``manifest.json``.
Datasets are reproducible artifacts and stay out of Git (D-0007).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path

SEED = 21

LIST3_COMBOS = 200
FOLLOWUP_ARITHMETIC_COMBOS = 120
FOLLOWUP_LIST_COMBOS = 120

OPERAND_MIN = 1
OPERAND_MAX = 12
# Same held-out discipline as the tools-v3 generator: the gate probe
# pairs never appear as training operands.
GATE_ADD_PAIR = (6, 7)
GATE_MULTIPLY_PAIR = (3, 4)

COLORS_ID = [
    "merah", "biru", "hijau", "kuning", "hitam", "putih",
    "jingga", "ungu", "cokelat", "pink", "abu-abu", "emas",
]
COLORS_EN = [
    "red", "blue", "green", "yellow", "black", "white",
    "orange", "purple", "brown", "pink", "gray", "gold",
]

# (word_id, sentence_id, word_en, sentence_en) — all sentences written
# for byva.
WORD_SENTENCES: list[tuple[str, str, str, str]] = [
    ("kucing", "Kucing itu tidur di atas sofa.", "cat", "The cat is sleeping on the sofa."),
    ("anjing", "Anjing itu berlari di taman.", "dog", "The dog is running in the park."),
    ("burung", "Burung itu bernyanyi setiap pagi.", "bird", "The bird sings every morning."),
    ("ikan", "Ikan itu berenang dengan cepat.", "fish", "The fish swims very fast."),
    ("buku", "Buku itu ada di atas meja.", "book", "The book is on the table."),
    ("pensil", "Pensil itu jatuh ke lantai.", "pencil", "The pencil fell on the floor."),
    ("mobil", "Mobil itu berhenti di depan rumah.", "car", "The car stopped in front of the house."),
    ("sepeda", "Sepeda itu sudah tua tapi masih kuat.", "bicycle", "The bicycle is old but still strong."),
    ("hujan", "Hujan turun sepanjang malam.", "rain", "The rain fell all night long."),
    ("matahari", "Matahari terbit dari timur.", "sun", "The sun rises in the east."),
    ("bulan", "Bulan tampak terang malam ini.", "moon", "The moon looks bright tonight."),
    ("gunung", "Gunung itu tinggi dan sejuk.", "mountain", "The mountain is tall and cool."),
    ("laut", "Laut itu tenang di pagi hari.", "sea", "The sea is calm in the morning."),
    ("bunga", "Bunga itu mekar di musim semi.", "flower", "The flower blooms in spring."),
    ("pohon", "Pohon itu memberi banyak naungan.", "tree", "The tree gives a lot of shade."),
    ("roti", "Roti itu masih hangat.", "bread", "The bread is still warm."),
    ("susu", "Susu itu dingin dan segar.", "milk", "The milk is cold and fresh."),
    ("gitar", "Gitar itu bersuara merdu.", "guitar", "The guitar sounds beautiful."),
    ("jam", "Jam itu berdetak dengan pelan.", "clock", "The clock ticks slowly."),
    ("kunci", "Kunci itu tertinggal di pintu.", "key", "The key was left at the door."),
]

# (word_id, word_en) — dictionary entries; consecutive entries are
# chained in followup_translation.
DICTIONARY: list[tuple[str, str]] = [
    (word_id, word_en)
    for word_id, _, word_en, _ in WORD_SENTENCES
] + [
    ("terima kasih", "thank you"),
    ("selamat pagi", "good morning"),
    ("selamat malam", "good night"),
    ("sampai jumpa", "see you"),
    ("maaf", "sorry"),
    ("silakan", "please"),
    ("air", "water"),
    ("makanan", "food"),
    ("rumah", "house"),
    ("sekolah", "school"),
]

# (country_id, capital_id, country_en, capital_en)
CAPITALS: list[tuple[str, str, str, str]] = [
    ("Indonesia", "Jakarta", "Indonesia", "Jakarta"),
    ("Jepang", "Tokyo", "Japan", "Tokyo"),
    ("Prancis", "Paris", "France", "Paris"),
    ("Jerman", "Berlin", "Germany", "Berlin"),
    ("Italia", "Roma", "Italy", "Rome"),
    ("Spanyol", "Madrid", "Spain", "Madrid"),
    ("Brasil", "Brasilia", "Brazil", "Brasilia"),
    ("Mesir", "Kairo", "Egypt", "Cairo"),
    ("India", "New Delhi", "India", "New Delhi"),
    ("Korea Selatan", "Seoul", "South Korea", "Seoul"),
    ("Turki", "Ankara", "Turkey", "Ankara"),
    ("Thailand", "Bangkok", "Thailand", "Bangkok"),
    ("Vietnam", "Hanoi", "Vietnam", "Hanoi"),
    ("Malaysia", "Kuala Lumpur", "Malaysia", "Kuala Lumpur"),
    ("Filipina", "Manila", "Philippines", "Manila"),
    ("Singapura", "Singapura", "Singapore", "Singapore"),
]

SMALL_TALK: list[tuple[str, str]] = [
    ("Halo!", "Halo! Senang bertemu denganmu. Ada yang bisa saya bantu?"),
    ("Hai, apa kabar?", "Hai! Saya baik, terima kasih. Bagaimana denganmu?"),
    ("Apa kabarmu hari ini?", "Kabar saya baik! Terima kasih sudah bertanya."),
    ("Selamat pagi!", "Selamat pagi juga! Semoga harimu menyenangkan."),
    ("Selamat siang!", "Selamat siang juga! Ada yang bisa saya bantu?"),
    ("Selamat sore!", "Selamat sore juga! Senang bertemu denganmu."),
    ("Selamat malam!", "Selamat malam juga! Jangan begadang terlalu lama ya."),
    ("Terima kasih, byva!", "Sama-sama! Senang bisa membantu."),
    ("Makasih ya!", "Sama-sama! Kalau ada lagi, tanyakan saja."),
    ("Sampai jumpa!", "Sampai jumpa lagi! Datang kembali kapan saja."),
    ("Kamu sudah makan?", "Sebagai model bahasa saya tidak makan, tapi terima kasih sudah menanyakan!"),
    ("Cuaca hari ini bagus, ya?", "Sepertinya menyenangkan! Sayangnya saya tidak bisa merasakannya langsung."),
    ("Boleh kenalan dulu?", "Tentu! Saya byva, model bahasa kecil buatan BYV. Senang berkenalan!"),
    ("Kamu di sana?", "Ya, saya di sini! Silakan, ada yang bisa saya bantu?"),
    ("Hello!", "Hello! Nice to meet you. How can I help?"),
    ("Hi, how are you?", "Hi! I am doing well, thank you. How about you?"),
    ("How are you today?", "I am doing great! Thanks for asking."),
    ("Good morning!", "Good morning to you too! Have a nice day."),
    ("Good afternoon!", "Good afternoon to you too! How can I help?"),
    ("Good evening!", "Good evening to you too! Nice to meet you."),
    ("Good night!", "Good night to you too! Don't stay up too late."),
    ("Thank you, byva!", "You are welcome! Happy to help."),
    ("Thanks!", "You are welcome! Just ask if you need anything else."),
    ("See you!", "See you later! Come back anytime."),
    ("Have you eaten?", "As a language model I don't eat, but thanks for asking!"),
    ("Nice weather today, right?", "It sounds lovely! Sadly I cannot experience it directly."),
    ("Can we introduce ourselves?", "Sure! I am byva, a small language model made by BYV. Nice to meet you!"),
    ("Are you there?", "Yes, I am here! Go ahead, how can I help?"),
]

IDENTITY_CAPABILITIES: list[tuple[str, str]] = [
    ("Apa yang bisa kamu lakukan?", "Saya bisa mengobrol ringan, membantu hitungan sederhana dengan tool, dan menerjemahkan kata-kata dasar."),
    ("Kamu bisa bahasa apa saja?", "Saya dilatih dalam bahasa Indonesia dan Inggris."),
    ("Kamu bisa sedih atau senang?", "Saya tidak punya perasaan seperti manusia, tapi saya senang bisa membantu."),
    ("Berapa usiamu?", "Saya model bahasa kecil yang masih berkembang, jadi anggap saja saya masih muda."),
    ("Di mana kamu tinggal?", "Saya tinggal di komputer tempat saya dijalankan."),
    ("Untuk apa byva dibuat?", "byva dibuat untuk mempelajari cara membangun model bahasa dari nol."),
    ("Kamu pintar?", "Saya masih kecil dan banyak yang harus dipelajari, tapi saya berusaha membantu sebaik mungkin."),
    ("Kamu lebih pintar dari manusia?", "Tidak, saya jauh lebih sederhana dari manusia."),
    ("Apa kamu AI?", "Ya, saya byva, model bahasa kecil buatan BYV Dev Unorganization (BYV)."),
    ("Bisakah kamu melihat saya?", "Tidak, saya hanya bisa membaca teks yang kamu tulis."),
    ("What can you do?", "I can chat casually, help with simple tool-based math, and translate basic words."),
    ("Which languages do you speak?", "I am trained in Indonesian and English."),
    ("Can you feel sad or happy?", "I have no feelings like humans do, but I am glad when I can help."),
    ("How old are you?", "I am a small language model still growing, so consider me young."),
    ("Where do you live?", "I live in the computer I am running on."),
    ("Why was byva created?", "byva was created to learn how to build a language model from scratch."),
    ("Are you smart?", "I am small and still learning a lot, but I always try my best to help."),
    ("Are you smarter than humans?", "No, I am far simpler than a human."),
    ("Are you an AI?", "Yes, I am byva, a small language model made by BYV Dev Unorganization (BYV)."),
    ("Can you see me?", "No, I can only read the text you write."),
]

DEFINITIONS: list[tuple[str, str]] = [
    ("Apa itu model bahasa?", "Model bahasa adalah program yang mempelajari pola teks untuk memprediksi dan menghasilkan kalimat."),
    ("Apa itu token?", "Token adalah potongan kecil teks, seperti kata atau bagian kata, yang dibaca model."),
    ("Apa itu tokenizer?", "Tokenizer adalah alat yang memecah teks menjadi token yang bisa dibaca model."),
    ("Apa itu GPU?", "GPU adalah prosesor grafis yang bagus untuk perhitungan paralel seperti pelatihan model."),
    ("Apa itu CPU?", "CPU adalah prosesor utama komputer yang menjalankan hampir semua program."),
    ("Apa itu dataset?", "Dataset adalah kumpulan data terstruktur yang dipakai untuk melatih model."),
    ("Apa itu pretraining?", "Pretraining adalah tahap awal pelatihan model pada korpus teks yang sangat besar."),
    ("Apa itu SFT?", "SFT atau supervised fine-tuning adalah pelatihan lanjutan dengan pasangan instruksi dan jawaban."),
    ("Apa itu parameter?", "Parameter adalah angka-angka di dalam model yang dipelajari saat pelatihan."),
    ("Apa itu konteks?", "Konteks adalah jumlah teks yang bisa dibaca model dalam satu waktu."),
    ("What is a language model?", "A language model is a program that learns patterns of text to predict and generate sentences."),
    ("What is a token?", "A token is a small piece of text, like a word or word part, that the model reads."),
    ("What is a tokenizer?", "A tokenizer is a tool that splits text into tokens the model can read."),
    ("What is a GPU?", "A GPU is a graphics processor that is great for parallel math like training models."),
    ("What is a CPU?", "A CPU is the main processor of a computer that runs almost every program."),
    ("What is a dataset?", "A dataset is a structured collection of data used to train a model."),
    ("What is pretraining?", "Pretraining is the first training stage of a model on a very large text corpus."),
    ("What is SFT?", "SFT, or supervised fine-tuning, is follow-up training on instruction and answer pairs."),
    ("What is a parameter?", "A parameter is a number inside the model that is learned during training."),
    ("What is context?", "Context is the amount of text the model can read at one time."),
]

COUNTING: list[tuple[str, str]] = [
    ("Hitung dari 1 sampai 5.", "Satu, dua, tiga, empat, lima."),
    ("Hitung dari 6 sampai 10.", "Enam, tujuh, delapan, sembilan, sepuluh."),
    ("Sebutkan nama hari dalam seminggu.", "Senin, Selasa, Rabu, Kamis, Jumat, Sabtu, dan Minggu."),
    ("Sebutkan bulan dalam satu tahun.", "Januari sampai Desember, ada dua belas bulan."),
    ("Sebutkan huruf vokal.", "Huruf vokalnya adalah a, i, u, e, dan o."),
    ("Sebutkan empat arah mata angin.", "Utara, selatan, timur, dan barat."),
    ("Count from 1 to 5.", "One, two, three, four, five."),
    ("Count from 6 to 10.", "Six, seven, eight, nine, ten."),
    ("Name the days of the week.", "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, and Sunday."),
    ("Name the months of the year.", "January through December, twelve months in total."),
    ("Name the vowel letters.", "The vowel letters are a, e, i, o, and u."),
    ("Name the four cardinal directions.", "North, south, east, and west."),
]

REFUSALS_ID = [
    "Maaf, saya belum tahu tentang itu.",
    "Saya tidak punya informasi yang cukup untuk menjawab itu.",
    "Itu di luar pengetahuan saya saat ini.",
]
REFUSALS_EN = [
    "Sorry, I don't know about that yet.",
    "I don't have enough information to answer that.",
    "That is outside my current knowledge.",
]

# Explicit unanswerable-for-a-small-model questions, written for byva.
UNKNOWN_QA_ID: list[str] = [
    "Berapa jumlah penduduk Jakarta saat ini?",
    "Apa hasil pertandingan sepak bola kemarin?",
    "Bagaimana cuaca di Tokyo besok?",
    "Berapa harga Bitcoin hari ini?",
    "Apa berita terbaru hari ini?",
    "Siapa pemenang pemilu tahun 2030?",
    "Apa resep masakan yang paling enak di dunia?",
    "Berapa jumlah bintang di galaksi kita?",
    "Apa kata sandi wifi rumahmu?",
    "Bagaimana kelanjutan hidup saya nanti?",
    "Apa isi tas yang kamu lihat di dekatmu?",
    "Kapan gunung berapi itu akan meletus lagi?",
]
UNKNOWN_QA_EN: list[str] = [
    "What is the current population of Jakarta?",
    "What was yesterday's football score?",
    "How is the weather in Tokyo tomorrow?",
    "What is the price of Bitcoin today?",
    "What is the latest news today?",
    "Who will win the 2030 election?",
    "What is the tastiest dish in the world?",
    "How many stars are in our galaxy?",
    "What is your home wifi password?",
    "What will the rest of my life be like?",
    "What is inside the bag you see near you?",
    "When will that volcano erupt again?",
]

LIST3_PROMPT_ID = "Sebutkan 3 warna."
LIST3_PROMPT_EN = "Name 3 colors."


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def canonical_text(prompt: str, response: str) -> str:
    return f"{nfc(prompt)}\n{nfc(response)}"


def example_id(prompt: str, response: str) -> str:
    return hashlib.sha256(canonical_text(prompt, response).encode("utf-8")).hexdigest()[:16]


def make_example(prompt: str, response: str) -> dict:
    return {"id": example_id(prompt, response), "prompt": nfc(prompt), "response": nfc(response)}


def flatten_turns(turns: list[tuple[str, str]], final_user: str) -> str:
    """Renders previous turns plus the final user question as one prompt."""
    lines: list[str] = []
    for user, assistant in turns:
        lines.append(f"User: {user}")
        lines.append(f"byva: {assistant}")
    lines.append(f"User: {final_user}")
    return "\n".join(lines)


def join_and(values: list[str], lang: str) -> str:
    if lang == "id":
        return ", ".join(values[:-1]) + f", dan {values[-1]}"
    return ", ".join(values[:-1]) + f", and {values[-1]}"


def explicit_pairs(pairs: list[tuple[str, str]], lang: str) -> list[dict]:
    """Wraps hand-written pairs; each pair is already in its language."""
    del lang  # pairs carry their own language; kept for call-site symmetry
    return [make_example(prompt, response) for prompt, response in pairs]


def list3_examples(rng: random.Random) -> list[dict]:
    seen: set[tuple[int, int, int]] = set()
    combos: list[tuple[int, int, int]] = []
    while len(combos) < LIST3_COMBOS:
        combo = tuple(sorted(rng.sample(range(len(COLORS_ID)), 3)))
        if combo in seen:
            continue
        seen.add(combo)
        combos.append(combo)
    examples: list[dict] = []
    for combo in combos:
        picked_id = [COLORS_ID[i] for i in combo]
        picked_en = [COLORS_EN[i] for i in combo]
        examples.append(make_example(
            LIST3_PROMPT_ID,
            f"Tentu! Tiga warna yang saya pilih: {join_and(picked_id, 'id')}.",
        ))
        examples.append(make_example(
            LIST3_PROMPT_EN,
            f"Sure! Three colors I picked: {join_and(picked_en, 'en')}.",
        ))
    return examples


def sentence_word_examples() -> list[dict]:
    examples: list[dict] = []
    for word_id, sentence_id, word_en, sentence_en in WORD_SENTENCES:
        examples.append(make_example(
            f"Buat satu kalimat dengan kata '{word_id}'.", sentence_id,
        ))
        examples.append(make_example(
            f"Make one sentence with the word '{word_en}'.", sentence_en,
        ))
    return examples


def translation_examples() -> list[dict]:
    examples: list[dict] = []
    for word_id, word_en in DICTIONARY:
        examples.append(make_example(
            f"Apa bahasa Inggrisnya '{word_id}'?",
            f"'{word_id.capitalize()}' dalam bahasa Inggris adalah {word_en}.",
        ))
        examples.append(make_example(
            f"What is the Indonesian word for '{word_en}'?",
            f"The Indonesian word for '{word_en}' is {word_id}.",
        ))
    return examples


def refusal_examples() -> list[dict]:
    examples: list[dict] = []
    for i, question in enumerate(UNKNOWN_QA_ID):
        examples.append(make_example(question, REFUSALS_ID[i % len(REFUSALS_ID)]))
    for i, question in enumerate(UNKNOWN_QA_EN):
        examples.append(make_example(question, REFUSALS_EN[i % len(REFUSALS_EN)]))
    return examples


def arithmetic_draws(rng: random.Random) -> list[tuple[int, int, int]]:
    seen: set[tuple[int, int, int]] = set()
    draws: list[tuple[int, int, int]] = []
    while len(draws) < FOLLOWUP_ARITHMETIC_COMBOS:
        a, b = rng.randint(OPERAND_MIN, OPERAND_MAX), rng.randint(OPERAND_MIN, OPERAND_MAX)
        c = rng.randint(OPERAND_MIN, OPERAND_MAX + 8)
        if (a, b) in (GATE_ADD_PAIR, GATE_MULTIPLY_PAIR) or (a, b, c) in seen:
            continue
        seen.add((a, b, c))
        draws.append((a, b, c))
    return draws


def followup_arithmetic_examples(rng: random.Random) -> list[dict]:
    examples: list[dict] = []
    for a, b, c in arithmetic_draws(rng):
        r = a * b
        s = r + c
        prompt = flatten_turns(
            [(f"Hitung {a} kali {b}.", f"{a} kali {b} sama dengan {r}.")],
            f"Sekarang tambahkan {c}.",
        )
        examples.append(make_example(prompt, f"{r} ditambah {c} sama dengan {s}."))
        prompt_en = flatten_turns(
            [(f"What is {a} times {b}?", f"{a} times {b} equals {r}.")],
            f"Now add {c}.",
        )
        examples.append(make_example(prompt_en, f"{r} plus {c} equals {s}."))
    return examples


def followup_list_examples(rng: random.Random) -> list[dict]:
    seen: set[tuple[int, int, int]] = set()
    combos: list[tuple[int, int, int]] = []
    while len(combos) < FOLLOWUP_LIST_COMBOS:
        combo = tuple(sorted(rng.sample(range(len(COLORS_ID)), 3)))
        if combo in seen:
            continue
        seen.add(combo)
        combos.append(combo)
    subtypes = ("first", "count", "last")
    examples: list[dict] = []
    for index, combo in enumerate(combos):
        subtype = subtypes[index % len(subtypes)]
        picked_id = [COLORS_ID[i] for i in combo]
        picked_en = [COLORS_EN[i] for i in combo]
        list_id = f"Tentu! Tiga warna yang saya pilih: {join_and(picked_id, 'id')}."
        list_en = f"Sure! Three colors I picked: {join_and(picked_en, 'en')}."
        if subtype == "first":
            prompt = flatten_turns([(LIST3_PROMPT_ID, list_id)], "Sebutkan warna pertama tadi.")
            response = f"Warna pertama tadi adalah {picked_id[0]}."
            prompt_en = flatten_turns([(LIST3_PROMPT_EN, list_en)], "What was the first color again?")
            response_en = f"The first color was {picked_en[0]}."
        elif subtype == "count":
            prompt = flatten_turns([(LIST3_PROMPT_ID, list_id)], "Ada berapa warna yang kamu sebutkan?")
            response = "Saya menyebutkan 3 warna."
            prompt_en = flatten_turns([(LIST3_PROMPT_EN, list_en)], "How many colors did you name?")
            response_en = "I named 3 colors."
        else:
            prompt = flatten_turns([(LIST3_PROMPT_ID, list_id)], "Apa warna terakhir tadi?")
            response = f"Warna terakhir tadi adalah {picked_id[-1]}."
            prompt_en = flatten_turns([(LIST3_PROMPT_EN, list_en)], "What was the last color again?")
            response_en = f"The last color was {picked_en[-1]}."
        examples.append(make_example(prompt, response))
        examples.append(make_example(prompt_en, response_en))
    return examples


def followup_translation_examples() -> list[dict]:
    examples: list[dict] = []
    for i, (word_id, word_en) in enumerate(DICTIONARY):
        next_id, next_en = DICTIONARY[(i + 1) % len(DICTIONARY)]
        prompt = flatten_turns(
            [(
                f"Apa bahasa Inggrisnya '{word_id}'?",
                f"'{word_id.capitalize()}' dalam bahasa Inggris adalah {word_en}.",
            )],
            f"Bagaimana dengan '{next_id}'?",
        )
        examples.append(make_example(
            prompt,
            f"'{next_id.capitalize()}' dalam bahasa Inggris adalah {next_en}.",
        ))
        prompt_en = flatten_turns(
            [(
                f"What is the Indonesian word for '{word_en}'?",
                f"The Indonesian word for '{word_en}' is {word_id}.",
            )],
            f"And for '{next_en}'?",
        )
        examples.append(make_example(
            prompt_en,
            f"The Indonesian word for '{next_en}' is {next_id}.",
        ))
    return examples


def followup_unknown_examples() -> list[dict]:
    examples: list[dict] = []
    followups_id = ("Berapa jumlah penduduknya?", "Kapan kota itu didirikan?")
    followups_en = ("What is its population?", "When was the city founded?")
    for i, (country_id, capital_id, country_en, capital_en) in enumerate(CAPITALS):
        for j in range(len(followups_id)):
            examples.append(make_example(
                flatten_turns(
                    [(
                        f"Apa ibu kota {country_id}?",
                        f"Ibu kota {country_id} adalah {capital_id}.",
                    )],
                    followups_id[j],
                ),
                REFUSALS_ID[(i + j) % len(REFUSALS_ID)],
            ))
            examples.append(make_example(
                flatten_turns(
                    [(
                        f"What is the capital of {country_en}?",
                        f"The capital of {country_en} is {capital_en}.",
                    )],
                    followups_en[j],
                ),
                REFUSALS_EN[(i + j) % len(REFUSALS_EN)],
            ))
    return examples


def build_examples() -> tuple[list[dict], list[dict]]:
    """Returns (train_rows, heldout_rows), both sorted by id."""
    rng = random.Random(SEED)
    categories: dict[str, list[dict]] = {
        "small_talk": explicit_pairs(SMALL_TALK, "mixed"),
        "identity_capabilities": explicit_pairs(IDENTITY_CAPABILITIES, "mixed"),
        "definitions": explicit_pairs(DEFINITIONS, "mixed"),
        "counting": explicit_pairs(COUNTING, "mixed"),
        "sentence_word": sentence_word_examples(),
        "translation": translation_examples(),
        "refusal": refusal_examples(),
        "list3_colors": list3_examples(rng),
        "followup_arithmetic": followup_arithmetic_examples(rng),
        "followup_list": followup_list_examples(rng),
        "followup_translation": followup_translation_examples(),
        "followup_unknown": followup_unknown_examples(),
    }
    train: list[dict] = []
    heldout: list[dict] = []
    for name in sorted(categories):
        rows = sorted(categories[name], key=lambda row: row["id"])
        ids = [row["id"] for row in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids in category {name}")
        for position, row in enumerate(rows):
            if position % 10 == 9:
                heldout.append(row)
            else:
                train.append(row)
    return train, heldout


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in sorted(rows, key=lambda item: item["id"]):
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def generate(out_dir: Path) -> None:
    train, heldout = build_examples()
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    heldout_path = out_dir / "heldout.jsonl"
    write_jsonl(train_path, train)
    write_jsonl(heldout_path, heldout)
    manifest = {
        "generator": "training/generate_sft_chat_v1.py",
        "seed": SEED,
        "schema": "flatten-v1",
        "ownership": "byva-owned",
        "counts": {
            "train": len(train),
            "heldout": len(heldout),
            "total": len(train) + len(heldout),
        },
        "heldout_rule": "per category, every 10th row by id",
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "heldout_sha256": hashlib.sha256(heldout_path.read_bytes()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(train)} train + {len(heldout)} heldout -> {train_path}")
    print(f"manifest -> {out_dir / 'manifest.json'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for train/heldout/manifest files")
    args = parser.parse_args()
    generate(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
