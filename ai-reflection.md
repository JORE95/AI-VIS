Jakub-k12542246
Phase 1 AI 

For Phase 1 with AI I was able to iterate and implement ideas faster. I had a direction in mind but AI aided in ideas for visualizations especially when it was difficult for me to come up with a way to show something. I ended up having way mmore visualizations made than I actually used. I had to control that ideas dont overflow into phase 2 but that only happened after an extensive session so i'd say it depleted relevant ideas for the research goal whihc is why it started going further into learned behavior analysis

Phase 2 without AI

For phase 2 I was a lot more conservative with the investigation since now all the work is on me. I think if AI was available i could push it further not just in terms of depth but also breadth and explore different paradigms. I really had to think about how to structure the visualizations so that the point is clear.

--------------------------------------------------

Amin-k51853858

- Faster implementation of methods and coding, as well as identifying the sources of errors in code,
- It helps compare different methods based on the specific problem and with having a good overview of the dataset (in our case at least),
- AI can be misleading when the query is too general or ambiguous, or when the user gives AI full control over decision-making. but, with specific and detailed task definitions, AI can enhance and support the work effectively.
- ⁠and also a very nice to have thing (without having a direct impact on the analyze and implemented methods itself) is how easy and fast it is to create dashbords and GUIs with AI, which also plays a big role for presenting and explaining the results more understandable and user freindlier (but you can tell more about it for sure).

--------------------------------------------------

Johannes-K12434699


**Name:** Johannes Rechenauer
**Student ID:** K12434699
**Group:** AI/VISards
**Phase:**  (Phase II) — “How does the model behave?”
**AI tool used:** ChatGPT,  Claud


# AI Reflection Report — Phase 2 (Johannes)

1. How I Used AI

At the beginning of the project, I mainly used AI to get some initial ideas and inspiration. During the actual analysis, I mostly relied on academic literature and the concepts discussed in the lectures. Towards the end, I used AI extensively to create the dashboard, integrate our visualizations and check for potential mistakes.
2. Strengths
- The speed at which AI generates and adapts code was particularly impressive.
- Compared to my previous experiences, AI responded much better to my instructions and feedback.
- The integration between ChatGPT and VS Code made the development process very convenient.
- Creating and adjusting visualizations was especially fast and efficient.

3. Limitations
- At times, the amount of code generated was overwhelming and difficult to follow.
- Even though we prepared and tested our analyses separately in an Experiments folder, keeping track of every change made by AI was challenging.
- Some visualizations were incorrectly assigned to models or displayed in the wrong order. Identifying and debugging these mistakes was time-consuming.
- Team collaboration became more difficult because development progressed so quickly that it was sometimes hard to keep up with each other's work.

4. Best Practices
- Develop and test analyses independently in Jupyter Notebooks first.
- Understand the underlying methods and results before asking AI to integrate them.
- Refer AI directly to existing and tested notebooks when creating dashboard visualizations.
- Verify generated visualizations against the original results.
- Communicate regularly with team members to ensure everyone understands the current state of the project.
5. Personal Reflection
In my opinion, AI was particularly useful for accelerating development and creating visualizations. However, I do not necessarily think that it reduced the overall workload. As AI becomes more capable, expectations regarding the quality and complexity of projects also increase.
--------------------------------------------------

Albin-k12554967


**Name:** Albin George Jose
**Student ID:** 12554967
**Group:** AI/VISards
**Phase:** Midpoint (Phase I) — “How does the model behave?”
**AI tool used:** DeepSeek API

## My part

I investigated whether the model's confidence can be trusted when images change
(selective prediction: keep only confident answers, then measure how many are right).

## What I used Gen AI for

- Brainstorming the trust/confidence direction.
- Designing the four figures (accuracy, trust curve, confidence histogram, predictions).
- Writing and correcting the script that reads the team's saved result CSVs.
- Interpreting results and checking that claims were supported by the data.

## Strengths observed

- Fast scaffolding of the analysis and plots.
- Traced every file write and found wrong paths/filenames before running.
- Explained mechanisms clearly when asked one line at a time.

## Limitations / failure patterns

- Undefined / mismatched names in generated code (e.g. `axs` vs `axes`) caused crashes.
- Mode/instruction drift: attempted to write after being asked not to.
- Multi-step blocks when one-line-at-a-time output was requested.
- Suggested code did not always match the real data schema.

## Best practices I adopted

- Verify column and file names against the real data before running.
- Anchor output paths to the script location.
- Syntax-check and check reachability before executing.
- Keep outputs in my own folder; read team data read-only.
- One change at a time; confirm before running or pushing.

## Reflection

AI was most useful as a fast drafting and checking partner, not as an authority.
It produced a first analysis quickly and pointed to an interesting question, but its
outputs needed constant verification against the actual data and repository. The main
lesson: AI shifts effort from writing to verifying.