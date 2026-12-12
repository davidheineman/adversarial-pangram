ok so basically consider this inkling experiment in results/tinker-alpaca-128/rewrite-scores-extrapolation.png. lets assume this is reasonably good extrapolation setup. we do 32 rounds of rewrites and we extrapolate to the cost of a score of 0. right now, that estimated cost is $16.24 in api credits it seems.

this is a nice way to compare different rewrite methods! QUEST is a pretty simple baseline but I'm curious if there are others we can try out. can you create a few alternatives and run them?

I want something similar to results/tinker-alpaca-128/view-extrapolation.html where I can see when you launch the experiment and see updates in real time

feel free to launch one experiment first, then implement another and launch and have a bunch running in parallel. but the rules of the same Alpaca prompts with same api for 30 rounds should be the same

try out a few methods!

have these results live in results/inkling-autoresearch-v1/

please use the MOST RECENT TINKER_API_KEY in my ~/.zshrc, the old one doesnt work

your comparison.png plot should look like  (results/tinker-alpaca-128/rewrite-scores-extrapolation.png) both in styling and in the xaxes. (you can make the legend text small to fit)

also please label the cost of the final y=0 point on the plot.

the html should just have the plot on it, and should live update in its js

launch more methods too!