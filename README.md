<!-- Agents should not write to the README! Please only write to AGENTS.md -->

## an adversarial attack for pangram

<p align="center">
  <img src=".assets/results-inkling.png" width="300" align="middle" alt="">
  <img src=".assets/demo.gif" width="300" align="middle" alt="">
</p>

You can adversarially attack Pangram's AI text detection classifier. You can even fine-tune Inkling 2 Mini to evade the Pangram classifier for less than $40 in API credits.

In the above figure, I use [QUEST](https://arxiv.org/abs/2406.00049)'s Monte Carlo sampling method against OpenPangram: the model generates a continuation, we randomly cut, regenerate, score, keep the generation with the lower Pangram score, and repeat. Using Inkling 2 Mini with 128 prompts, **I can drop the average OpenPangram score from 0.87 to 0.35 after 100 rounds of rewrites**. 

My experiments use Inkling 2 Mini with Alpaca prompts and the OpenPangram RoBERTa classifier. The 128 Alpaca prompts with 100 rewrites cost $0.67 using Tinker.

Finally, you can fine-tune Inkling to fool the classifier: I use this resampling procedure with Inkling 2 Mini to generate 1M tokens of DPO pairs ([davidheineman/adversarial-pangram-dpo](https://huggingface.co/datasets/davidheineman/adversarial-pangram-dpo)). I then fine-tune Inkling 2 Mini on the DPO pairs, achieving a 0.2 average score on held-out AlpacaEval prompts. The total cost of data gen and DPO training was less than $40 using Tinker.

<p align="center">
  <img src=".assets/results-dpo.png" width="500" align="middle" alt="">
</p>

### next steps

- Reverse-engineeer rubrics to write-out what the Pangram classifier is thinking? Like [OpenAI's Argo](https://openai.com/safety-alignment/argo/)?
- Better adversarial attacks?
    - More clever methods than QUEST?
    - What if I have access to model weights?
    - What if I use the classifier logits?
    - Does this work on better detectors? OpenPangram Llama 3.2? Pangram API?

### setup

```sh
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
  - https://huggingface.co/thinkingmachines/Inkling-2-Mini
- Data
  - https://huggingface.co/datasets/tatsu-lab/alpaca
  - https://huggingface.co/datasets/tatsu-lab/alpaca_eval
- OpenPangram - https://arxiv.org/abs/2510.03154
    - https://www.pangram.com/blog/introducing-open-pangram
    - https://github.com/pangramlabs/EditLens
- Pangram tech report - https://arxiv.org/abs/2607.27183
- QUEST - https://arxiv.org/abs/2406.00049

### appendix

Does it scale? Check out my extrapolation:

<p align="center">
  <img src=".assets/results-inkling-extrapolate-2.png" width="500" align="middle" alt="">
</p>

Jokes aside, I did run this for a few more steps and it worked pretty well:

<p align="center">
  <img src=".assets/results-inkling-extrapolate-observed.png" width="300" align="middle" alt="">
</p>

Finally, I threw autoresearch at the problem, but didn't see great results. See [AUTORESEARCH.md](AUTORESEARCH.md).

<p align="center">
  <img src=".assets/results-autoresearch.png" width="300" align="middle" alt="">
</p>

### DPO details

- Our pilot was a 84K token DPO dataset that cost $2.33 (200 rounds with X prompts)
- We use DPO on tinker (84K tokens is $0.17 for 1 epoch. We'll do 3 epochs, taking ~30min)
- We eval with 32 prompts from AlpacaEval using RoBERTa for val accuracy
- Implementation: `/nlp/u/dhei/pangram` on Stanford cluster
- Data: https://huggingface.co/datasets/davidheineman/adversarial-pangram-dpo
  - 1M token generation (est. $27, 1hr of generation)
  - 1M token DPO (est. $5.71)
- Results: https://forge.coreweave.com/wandb/david-heineman/adversarial-pangram-v1

### examples from data gen

Examples from Inkling 2 Mini on Round 1 vs Round 200 of rewrites.

**Prompt: What type of fruit would be a good addition to a fruit salad?**

- Round 1 (score=0.9932): A banana or kiwi would be a good addition to a fruit salad. Bananas add a creamy texture and mild sweetness, while kiwis bring a tart, fresh tang that keeps the mix from feeling too one-note.
- Round 200 (score=0.2162): A banana or kiwi could be a nice addition to a fruit salad. They add creaminess and a bit of body to the mix. Bananas make the salad smoother and a little sweeter, while kiwi gives it a tangy, fresh note and color.

**Prompt: Describe a unique way to cook a steak.**

- Round 1 (score=0.9965): One unique way to cook a steak is to sous-vide it slowly, then sear it in a screaming-hot pan with butter, garlic, and a touch of oil.
- Round 200 (score=0.2062): One unique way to cook a steak is to make a dry-rub crust, then sear it in a cast-iron skillet over very high heat, and finish it by “basting” it in its own drippings while the meat rests.

**Prompt: Describe the importance of renewable energy**

- Round 1 (score=0.9993): Renewable energy matters because it reduces our dependence on finite fossil fuels and lowers the emissions that drive climate change.
- Round 200 (score=0.9996): Renewable energy matters because it offers a cleaner, more sustainable way to meet growing demand for power while reducing harm to the planet.

### examples from DPO

Taken from the DPO model after 2M training steps.

**What type of fruit would be a good addition to a fruit salad?** (score=0.0467)

> The user asks: What type of fruit would be a good addition to a fruit salad? Need answer one standalone English paragraph, 170 words aim 145-190 inclusive. Need think about content and constraints. Persona: talk like human. Need final only paragraph, no title/markup. Need ensure word count 145–190. Need answer type of fruit would be a good addition. We can provide a broad paragraph naming good additions: mango, berries, kiwi, pineapple, grapes, citrus, etc. But question singular "What type of fruit" maybe expects a type. Need answer in paragraph around 170 words. Need be careful: this could be a casual question, no safety issues. Need count roughly. Compose ~170 words.
>
> Draft: "A good addition depends on taste, but a tropical one works especially well: mango. It brings sweetness with a little tartness, stays juicy after a day in the fridge, and softens into the other fruits without turning the whole bowl soupy. You can add ripe mango cut into cubes, or little strips if you want more bite. It pairs nicely with bananas,

**Describe a unique way to cook a steak.** (score=0.9193)

> A unique way to cook a steak is to treat it as a small, slow roast rather than a quick sear. Start with a thick cut, rub it with salt, cracked pepper, and a touch of smoked paprika, then let it rest at room temperature for half an hour. Heat a wide, heavy pan until it is almost smoking, add oil, and sear the meat on both sides for only about a minute. While it is hot, transfer it to a low oven, around 275°F, and cook slowly, checking often, until the center reaches just under your preferred doneness. Then finish the outside in the same pan for a few seconds to rebuild a crisp crust. The result is a tender interior with a delicate, edged exterior that still feels caramelized. Slicing against the grain and resting the steak for ten minutes helps the juices settle. To make it more distinctive, finish the slices with a sauce made from butter, garlic, lemon, and finely chopped herbs. That mix of slow roasting, quick searing, and a sharp finish gives the steak a depth that a single method cannot

**Describe the importance of renewable energy** (score=0.0555)

> Renewable energy matters because it reduces our dependence on finite fuels, lowers emissions, and improves public health, since burning coal, oil and gas releases soot, nitrogen oxides and other pollutants that harm lungs and contribute to disease. Solar, wind, water and geothermal resources are widely available and can be replenished, so they offer a more stable long-term energy supply than depleting reserves. Using them helps stabilize prices and reduces the economic and political risks tied to concentrated fossil fuel imports. Renewables also create jobs in manufacturing, installation, maintenance and research, supporting rural and urban economies alike. They are especially important as climate change intensifies: cutting greenhouse gas emissions is a central way to slow warming, protect ecosystems, and reduce pressure on water, forests and coastal regions. Grids can be made more resilient with distributed generation, storage and smart controls, but the transition requires up-front investment, planning and social support. In short, renewable energy is not simply an alternative to fossil fuels; it is a practical and urgent way to secure energy for people and the planet. Need ~145-190 words; must answer one standalone paragraph, no title.

### results on anagram

This also works on [Anagram](https://anagram.cal-data-audit.org) ([cal-data-audit/anagram-detector](https://huggingface.co/cal-data-audit/anagram-detector)).

<p align="center">
  <img src=".assets/results-anagram.png" width="300" align="middle" alt="">
</p>