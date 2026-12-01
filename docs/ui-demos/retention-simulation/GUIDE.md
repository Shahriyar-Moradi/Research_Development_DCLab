# DCLab team workspace demo guide

## Run a case with AI teammates

Open the [live scenario lab](http://127.0.0.1:8789/) on the computer running DCLab. You are the business owner. Five team desks share the same brief, decisions and evidence. A coordinator asks OpenRouter to select an available task. The selected desk receives the case history and the output of its tool, then writes a handoff for the receiving team. The same configured model can play several roles.

| Try this case | What the team investigates | What to look for |
| --- | --- | --- |
| Dinner rush ETA | Estimate minutes from dispatch to arrival for a 5.5 km route. ML can fit a distance-only model or use the kitchen queue recorded at dispatch. | Compare the quoted time with its average absolute error on 300 validation orders. The number of couriers is a staffing constraint. The demo has no measured relationship between staffing and travel time. |
| Renewal outreach | Estimate non-renewal risk before expiry and reserve offers within the call limit. ML can compare usage alone with usage plus previous support tickets. | €120 at €10 per offer funds at most 12 calls. Change Sales capacity to 6 to see the proposal shrink. Ask Data Science whether this evidence shows that contacting an account prevents churn. |
| Price experiment | Compare €100 and €105 offers in a synthetic randomized trial with 600 exposures per arm. | Ask ML for the uncertainty interval. Revenue per offer includes people who saw the price and bought nothing. The owner’s limit applies to a proposed future pilot. |

### Take the delivery case from question to decision

1. Choose **Dinner rush ETA**. Leave the limit at six couriers and add a short instruction, such as comparing the distance-only estimate with the queue-aware estimate. Choose **Start live case**. Opening the page and creating the case are free.
2. Choose **Run one AI turn**. Read the sending and receiving team above the handoff. Expand **Why this task?** for the coordinator’s explanation. **Case evidence** contains the tool’s measured results.
3. Select **Data Science**, then enter a question under **Ask a team** and choose **Send to desk**. Ask which information was available at dispatch. The reply enters the shared case history. Select **All teams** under **Show handoffs** to return to the full conversation.
4. Choose **Watch until review**. Pause after any turn to inspect a desk. The model can vary the order of tasks or choose a second analysis. The workflow requires a target check, an analysis, capacity and terms before Business can submit its proposal.
5. Review the ETA and validation error. To reopen the proposal, change the operating limit or team instruction and select **Request revision**. Sales and Marketing check the constraints again. Set the limit to zero to see approval blocked.
6. Choose **Approve simulation** to record your decision. **Download brief** saves the visible handoffs and evidence as Markdown. Reloading restores the latest case for each scenario in the same browser. **New case** starts a separate run.

### Start the local server or play a recording

From the repository root, use the existing DCLab Python environment with the gateway’s OpenRouter credentials and a priced model configured for the decision and specialist roles.

```sh
.venv/bin/python -m dclab_rnd.scenario_room --port 8789 --cap-eur 0.25
```

The server binds to the local computer. The default €0.25 budget is shared across cases in the demo’s local storage and carries across restarts. The gateway checks the estimated cost before each request. A workflow turn normally makes two model calls. A desk question makes one. If the provider fails or returns an unusable response, the turn stays at the last saved step. Retrying can incur another charge. Use **Refresh case** after a stale-update warning.

For playback, open the [offline scenario lab](ai-room.html) directly as a file, or select **Watch a recorded case** on the local server. **Next recorded turn** advances through saved model replies. **Show recorded approval** reveals the end. Playback uses the original operating limits. Switch to **Return to live case** to try a different brief or ask a question.

All three cases use invented data. Live turns send the case summary, relevant history, computed evidence and your team questions to OpenRouter. Use fictional details. Python trains the demonstration models and calculates the metrics. Only the owner can approve the proposal, and approval is recorded inside the simulation.

### Check the saved results

In the recorded delivery case, the queue-aware model estimated **30.5 minutes** for the demonstration order. Its mean absolute error was **2.35 minutes** on 300 synthetic validation orders. That error summarizes the validation set. A particular order can take much longer.

In the recorded pricing case, the difference between the two groups was **€0.11 per offer**, with an approximate 95% interval from **−€4.47 to +€4.68**. Both a decrease and an increase are plausible in this example. In the renewal recording, inspect the funded list, then read Data Science’s answer about the difference between predicting risk and changing an outcome.

To exercise the current implementation yourself, run the following from the repository root. It prints the planned cases. Adding `--yes` makes billable calls and writes a verified local evaluation record. All built-in test cases use synthetic data.

```sh
.venv/bin/python -m dclab_rnd.scenario_room.record --cap-eur 0.05
```

## Explore the original renewal workspace

[Open the team room](index.html) to decide which of 120 customers approaching renewal should receive a call and a €10 credit. Everything runs locally. Open the HTML file in a desktop browser, keeping its adjacent JavaScript and CSS files in the same folder. The demo uses invented accounts and sends no messages to customers.

## First visit

1. Choose **Watch the teams work**. Business sends three requests. Data Science checks the prediction target while Sales and Marketing work on call capacity and budget.
2. Follow the desk conversation as the simulation switches between teammates. **Pause and take over** lets you make choices. **Step** advances one simulated team decision. Selecting a desk or switching views also pauses playback.
3. Watch mode stops when Business has a proposal. Open **Decision brief**. Under the default limits, 18 call slots and €120 of credit allow **12 offers**, with another 12 customers assigned to comparison.
4. Choose **Open Business desk**, then **Approve and reveal renewals**. Read the closing handoffs from Sales, Marketing and Data Science. Return to the brief for group outcomes and **Download report** for a Markdown record. Restart opens a confirmation before clearing this case.

## Find your way around

| View | What to use it for |
| --- | --- |
| Team room | Choose a team desk, read its conversation, inspect the current task and act as its human owner. The shared campaign brief summarizes inputs returned so far. Filter agent handoffs by team to follow a particular exchange. |
| Model evidence | Inspect the prediction contract, rows available for training and validation, each model run, and the risk distribution among eligible customers. |
| Decision brief | Inspect committed limits, try a different budget, request revisions, compare proposal versions, filter the customer list and download a report. |
| Calculation walkthrough | Open a separate step-by-step scenario to explore the arithmetic. Its controls and saved run are independent of the team room. |

On a narrow screen, scroll the team strip horizontally to reach all five desks. Opening a desk shows the task for that person. **Agent report** summarizes the desk’s last handoff and the next decision. An optional note attaches to the next manual action and stays in that desk’s transcript. Use the action buttons to make decisions.

## Run it yourself

| Team | Human decision | Agent action |
| --- | --- | --- |
| Business · Mina | Start the renewal campaign. | Ask Data Science to rank customers, Sales to confirm capacity and Marketing to confirm funds. |
| Data Science · Niloufar | Confirm non-renewal by expiry as the outcome, or ask Business about explicit cancellations. | Check whether the recorded label answers the question and send the agreed task to ML. |
| Machine Learning · Kaveh | Choose usage only or usage plus past support tickets. Review the score and send it to Data Science, or change inputs and retrain. | Fit logistic regression, compare it with a constant prediction and use the lower-error method for ranking. |
| Data Science · Niloufar | Review the interpretation and send the findings to Business. | Rank customers by risk and propose matched groups. |
| Sales · Raha | Confirm how many customers can be called, from 0 to 30. | Return the weekly call limit. The call list includes customers with contact consent and offer eligibility. |
| Marketing · Ava | Confirm the budget, from €0 to €300. | Return the credit available at €10 per offer. |
| Business · Mina | Approve the current proposal or ask for a revision. | Assemble the list after all inputs arrive, record the decision, then reveal simulated outcomes. |

Sales and Marketing can respond as soon as Business dispatches their requests. ML waits for Data Science to confirm the target. Approval requires a current proposal with at least one funded call.

## Three experiments to try

### Challenge the definition of churn

From the Data Science desk, choose **Ask about explicit cancellations**. The records tell you whether a customer renewed. An explicit cancellation would need its own event record. Business can confirm non-renewal and return the task to Data Science, or put the case on hold. On a held case, **Reopen with non-renewal as the target** sends the revised question back for review. It does not add cancellation data.

### Compare two models

At the ML desk, train with usage only. Review **Model evidence**, return to ML and choose **Change inputs and retrain**. Train again with support tickets. The two rows show the model and baseline Brier scores on the same 300 validation contracts. A lower Brier score means the predicted probabilities were closer to the observed outcomes on average. The chart counts eligible accounts in each risk band for the current ranking method. Only the evaluation you release advances the case.

The first 900 synthetic contracts provide training examples. The following 300 provide validation examples. The campaign scores 120 separate accounts. Neither customer identifiers nor renewal outcomes are model inputs. Validation results help select the model. They are not independent estimates of its future performance.

### Revise a proposal before approving it

1. Let the teams produce the default proposal. Open **Decision brief**.
2. Set **Sales capacity** to 4 and **Offer budget** to €80. The preview shows 4 planned calls, 4 comparison customers and €40 reserved. Moving the sliders only changes the preview.
3. Choose **Send revised limits to teams**. Both desks receive requests. Visit Sales and Marketing to confirm or edit their proposed values. The current list is withdrawn while either response is outstanding.
4. After both replies, inspect **Proposal history**. With the proposed inputs accepted, the old version has 12 calls and the new version has 4. The model is reused.
5. Try €0 before approval. The resulting proposal is blocked. Restore a budget of at least €10 and at least one call slot to continue.

The number of calls is the smallest of three limits: available call slots, the number of whole €10 credits the budget covers, and the number of eligible customer pairs. Customers are paired by estimated risk. A fixed random draw assigns one member of each pair to the offer group.

## Read and save the result

The customer list shows the account, group, estimated risk and model inputs. Outcomes stay hidden until Business approves. The simulator assumes an offer reduces the recipient’s underlying non-renewal risk by 24% relative to their original risk. The resulting counts are simulated observations from small groups. They cannot establish the real effect of a retention offer.

**Download report** works before or after approval. It exports the current status, recorded model scores, proposal versions, currently assigned synthetic customers and inter-team handoffs. A completed report also includes renewal outcomes. Desk notes are excluded. Reloading in the same browser restores submitted decisions when browser storage is available. Unsent notes and slider previews are temporary. Older saved sessions may contain only their latest model or proposal because earlier versions of the demo did not record structured histories.
