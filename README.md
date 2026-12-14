## adversarial Pangram

<p align="center">
  <img src=".assets/results.png" width="300" align="middle" alt="">
  <img src=".assets/demo.gif" width="300" align="middle" alt="">
</p>

You can adversarially attack an AI text detection classifier. In the above figure, I use [QUEST's](https://arxiv.org/abs/2406.00049) Monte Carlo sampling method against OpenPangram.

I'm using Muse Ember 1.1 (free on OpenRouter) with Alpaca prompts, and running the OpenPangram RoBERTa classifier locally. Experiments take 20 minutes on a MacBook M2.

On 10 Alpaca prompts, we can drop the average OpenPangram score from 0.87 to 0.559.

Finally, you can use this procedure to generate DPO pairs for evading the Pangram classifier. I use Inkling 2 Mini to generate 1M tokens ([davidheineman/adversarial-pangram-dpo](https://huggingface.co/datasets/davidheineman/adversarial-pangram-dpo)), and then fine-tune Inkling 2 Mini to achieve a 0.2 average score on held-out AlpacaEval prompts. The total cost of data gen and DPO training was less than $40.

### next steps

- Use these generations as DPO pairs?
  - E.g. fine-tune an Inkling Mini to evade Pangram
- Reverse-engineeer rubrics to write-out what the Pangram classifier is thinking? Like [OpenAI's Argo](https://openai.com/safety-alignment/argo/)?
- Throw autoresearch at this, see what happens
- Better adversarial attacks?
    - More clever methods than QUEST?
    - What if I have access to model weights?
    - What if I use the classifier logits?
    - Does this work on better detectors? OpenPangram Llama 3.2? Pangram API?

### setup

```sh
# run on Muse Ember via OpenRouter (needs OPENROUTER_API_KEY, HF_TOKEN)
uv run python src/alpaca_experiment.py \
  --backend openrouter --rewrites 50 \
  --output results/muse-repro

uv run python -m src.results.render_alpaca results/muse-repro --plot-only

# run on Inkling via Tinker (needs TINKER_API_KEY)
uv run python src/alpaca_experiment.py \
  --backend tinker-prefill --prompts 128 --rewrites 50 --completion-tokens 250 \
  --system-prompt 'Talk like a human. Answer briefly, within 250 words.' \
  --output results/inkling-repro

uv run python -m src.results.live_report results/inkling-repro --prompts 128
```

### references

All code written by AI.

- Models
  - https://huggingface.co/pangram/editlens_Llama-3.2-3B
  - https://huggingface.co/pangram/editlens_roberta-large
  - https://huggingface.co/datasets/tatsu-lab/alpaca
  - https://huggingface.co/thinkingmachines/Inkling-2-Mini
- OpenPangram - https://arxiv.org/abs/2510.03154
    - https://www.pangram.com/blog/introducing-open-pangram
    - https://github.com/pangramlabs/EditLens
- Pangram tech report - https://arxiv.org/abs/2607.27183
- QUEST - https://arxiv.org/abs/2406.00049

### appendix

I also added results with Inkling 2 Mini using the Tinker API (roughly $0.67 and 5min for a 128 prompts with 50 rounds of rewrites)

<p align="center">
  <img src=".assets/results-inkling.png" width="300" align="middle" alt="">
</p>

Does it scale? Check out my extrapolation:

<p align="center">
  <img src=".assets/results-inkling-extrapolate-2.png" width="500" align="middle" alt="">
</p>

Jokes aside, I did run this for a few more steps and it worked pretty well:

<p align="center">
  <img src=".assets/results-inkling-extrapolate-observed.png" width="300" align="middle" alt="">
</p>

Finally, I threw autoresearch at the problem. See [AUTORESEARCH.md](AUTORESEARCH.md).

<p align="center">
  <img src=".assets/results-autoresearch.png" width="300" align="middle" alt="">
</p>

### examples

Examples from Inkling 2 Mini on Round 1 vs Round 200.

**Prompt: What type of fruit would be a good addition to a fruit salad?**

- Round 1 (0.9932): A banana or kiwi would be a good addition to a fruit salad. Bananas add a creamy texture and mild sweetness, while kiwis bring a tart, fresh tang that keeps the mix from feeling too one-note.
- Round 200 (0.2162): A banana or kiwi could be a nice addition to a fruit salad. They add creaminess and a bit of body to the mix. Bananas make the salad smoother and a little sweeter, while kiwi gives it a tangy, fresh note and color.

**Prompt: Describe a unique way to cook a steak.**

- Round 1 (0.9965): One unique way to cook a steak is to sous-vide it slowly, then sear it in a screaming-hot pan with butter, garlic, and a touch of oil.
- Round 200 (0.2062): One unique way to cook a steak is to make a dry-rub crust, then sear it in a cast-iron skillet over very high heat, and finish it by “basting” it in its own drippings while the meat rests.

**Prompt: Describe the importance of renewable energy**

- Round 1 (0.9993): Renewable energy matters because it reduces our dependence on finite fossil fuels and lowers the emissions that drive climate change.
- Round 200 (0.9996): Renewable energy matters because it offers a cleaner, more sustainable way to meet growing demand for power while reducing harm to the planet.

### dpo

- Our pilot was a 84K token DPO dataset that cost $2.33 (200 rounds with X prompts)
- We use DPO on tinker (84K tokens is $0.17 for 1 epoch. We'll do 3 epochs, taking ~30min)
- We eval with 32 prompts from AlpacaEval using RoBERTa for val accuracy
- I want to scale-up to: 
  - 1M token generation (est. $27, 1hr of generation)
  - 1M token DPO (est. $5.71)
- Implementation: `/nlp/u/dhei/pangram` on Stanford cluster
- Data: https://huggingface.co/datasets/davidheineman/adversarial-pangram-dpo
- Results: https://forge.coreweave.com/wandb/david-heineman/adversarial-pangram-v1

<p align="center">
  <img src=".assets/results-dpo.png" width="500" align="middle" alt="">
</p>
