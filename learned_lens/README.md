# Train a lens on Inkling activations

Extract learned_lens/ into your challenge checkout after the coda and compare.py patches. From the same laptop shell that ran coda, run:

```bash
bash learned_lens/run_laptop.sh
```

This needs your NDIF credentials on the laptop and your usual SSH access to sra@omen. It downloads the public checkpoint vocabulary matrix, collects two normalized final-token vectors per prompt, and transfers the training cache and matrix to /mnt/data1/sra/medhansh/looped-lens-trained. On the server it prepares a separate CUDA environment and runs train.py. The script retrieves the chosen adapter and prints dev and held-out scores using the local challenge string-match judge. No credential is copied to the GPU machine. Completed activation batches are reused on retry. Keep the laptop awake during collection.

Each of the 40 lookup training tables is queried five ways, with every answer used once. Another 200 arithmetic prompts balance addition and subtraction probabilistically. The 80 validation prompts use fresh random draws; templates and answer vocabulary overlap. Validation selects the adapter using mean per-family recall in the union of both top-ten lists. The subsequent dev/heldout evaluation replays the competition's actual plurality rule using cached native coda votes for the other visits. Local replay runs in FP32 on compressed activation caches; near-tied tokens can differ on NDIF. Treat the previously examined 56-question heldout split as a regression set. It has already informed design decisions.

For an NDIF practice run of the selected adapter, after reviewing the local scores, publish the trained weights to a Hugging Face repo you control (this command uploads a file and needs a write token):

```bash
.venv/bin/python learned_lens/publish.py YOUR_HF_USERNAME/inkling-lens
.venv/bin/python submit.py --local --submission learned_lens/entry
```

A private repo needs HF_TOKEN with read access when running the entry. The generated weights.json pins the adapter by its content-derived filename. The filename must remain available. The default run does not submit to the competition. A public leaderboard entry requires the separate submit.py --team command and the challenge publication terms.

Derived entry code is under the upstream MIT license, included here.
