<!-- software-factory:start -->
## Software Factory

Use the original Paperclip task for scope, evidence, and Decisions. Reuse its
isolated worktree. Use a Software Delivery Case when work passes between agents.

For tasks Shawn creates, bring him either a clarified task to approve or revise,
or a reviewed PR with a release recommendation to approve or revise. When
PostHog invokes Triage and an alert warrants a fix, investigate, implement, and
review the fix, then open a PR and bring Shawn the release Decision. Record
the exact PR and reviewed head in that Decision. Merge or deploy the reviewed
change only after Shawn approves its release. Route revisions on the same task
and ask for fresh approval when the reviewed change changes.

Keep task-specific approvals and exceptions in Paperclip. Document durable
project commands and constraints in this file. If a command requires owner
approval, record the task, command, and environment in the Decision.
<!-- software-factory:end -->
