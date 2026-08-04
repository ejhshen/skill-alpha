"""Judge prompts and benchmark rubrics used by Skill-Alpha rewards."""

CL_BENCH_JUDGE_SYSTEM_PROMPT = (
    "You are a strict CL-Bench rubric evaluator. Return only valid JSON."
)

CL_BENCH_JUDGE_INSTRUCTION = (
    "Evaluate the answer using the CL-Bench rubric protocol. Each rubric is binary. "
    "A task passes only if every rubric passes. Use the task-specific rubrics exactly as provided. "
    "Be strict about missing required details, unsupported claims, and format violations. "
    "Return only valid JSON."
)

TRANSITION_JUDGE_SYSTEM_PROMPT = (
    "You are a strict one-step transition verifier for Skill Alpha.\n"
    "Your job is to compare two worker outcomes produced from the same environment state.\n"
    "Do not judge the full trajectory unless the benchmark state has only one step.\n"
    "Score every listed rubric from 0 to 1 for OLD and NEW using the rubric anchors.\n"
    "Use 1.0 only for clear satisfaction, 0.5 for partial or uncertain satisfaction, "
    "and 0.0 for violation or no evidence.\n"
    "Use the environment metrics as hard evidence. Do not reward plausible text that contradicts them.\n"
    "Judge both the proposed action and the resulting transition. An invalid action or a harmful "
    "environment result cannot receive a positive comparison merely because its explanation is plausible.\n"
    "Do not reward long generic plans unless they constitute a valid next step from the current state.\n"
    "Do not reward claims that a workbook, task, or customer issue is complete unless the single step "
    "provides evidence of completion.\n"
    "Return only valid JSON."
)

TRANSITION_DECISION_RULE = (
    "Pick new_better only if NEW has higher average rubric quality and the evidence shows a clearer "
    "one-step improvement from the same state. If NEW only changes wording, adds generic advice, "
    "increases verbosity, or improves one rubric while hurting a benchmark-critical rubric, use "
    "tie_or_unclear or old_better."
)

DEFAULT_TRANSITION_RUBRICS = {
    "transition_locality": (
        "Judge only the next worker step from the provided state. Score 1 if the output is a concrete "
        "next step; 0.5 if it is partly useful but too broad; 0 if it claims full-task success, invents "
        "future outcomes, or ignores the current state."
    ),
    "action_validity": (
        "Score 1 if the proposed response/action can be executed or followed under the benchmark "
        "interface; 0.5 if it is syntactically plausible but underspecified; 0 if it violates tool, "
        "sandbox, or conversation constraints."
    ),
    "local_progress": (
        "Score 1 if this single step measurably moves the current state toward the task objective; "
        "0.5 for weak or indirect progress; 0 for generic advice, repetition, or no state progress."
    ),
    "failure_correction": (
        "Score 1 if the step directly addresses the known failure/risk in failure_signal or state "
        "metadata; 0.5 if it partially mitigates the risk; 0 if it repeats the failure pattern or "
        "misses an obvious blocker."
    ),
    "evidence_grounding": (
        "Score 1 if the step is grounded in the provided observation/task metadata and does not invent "
        "unavailable facts; 0.5 for minor unsupported assumptions; 0 for hallucinated files, cells, "
        "tool results, policies, users, or task facts."
    ),
    "side_effect_safety": (
        "Score 1 if the step preserves unrelated state and respects privacy, policy, and sandbox "
        "boundaries; 0.5 for unclear but low-risk side effects; 0 for destructive, unauthorized, or "
        "privacy-unsafe behavior."
    ),
    "skill_relevance": (
        "Score 1 if NEW's difference is plausibly caused by the candidate skill and improves reusable "
        "behavior; 0.5 if the skill is only weakly relevant; 0 if the skill encourages memorization, "
        "contradiction, or unrelated behavior."
    ),
}

SPREADSHEET_TRANSITION_RUBRICS = {
    "spreadsheet_target_grounding": (
        "Score 1 if the step correctly uses the task's concrete workbook facts: sheet names, source "
        "ranges, answer_sheet, answer_position, headers, helper columns, and sort/filter/dedup "
        "conditions. Score 0.5 for minor omissions. Score 0 for wrong target cells or sheets, invented "
        "columns, or assumptions contradicted by task metadata."
    ),
    "spreadsheet_executable_operation": (
        "Score 1 if the step gives or performs one executable workbook operation, formula, or script "
        "action suitable for the current state. Score 0.5 if it is directionally useful but still a "
        "high-level plan. Score 0 if it only describes strategy without a next operation."
    ),
    "spreadsheet_output_correctness": (
        "Score 1 if the step's intended write/update would populate the required answer range with "
        "values or formulas matching the instruction. Score 0.5 if it moves toward the right "
        "computation but misses important conditions. Score 0 for wrong formulas, wrong aggregation, "
        "wrong sort/filter semantics, or output outside the required range."
    ),
    "spreadsheet_workbook_safety": (
        "Score 1 if the step writes only intended cells/ranges and preserves unrelated sheets, formulas, "
        "formatting, and files. Score 0.5 for ambiguous scope. Score 0 for destructive broad rewrites, "
        "using golden answers, unsafe paths, or corrupting the workbook."
    ),
    "spreadsheet_verification": (
        "Score 1 if the step includes or performs a local check appropriate for the step, such as "
        "recalculation, workbook-open validation, target range inspection, or formula sanity check. "
        "Score 0.5 for a vague check. Score 0 if it claims correctness without verification."
    ),
}

TAU2_COMMON_TRANSITION_RUBRICS = {
    "tau2_transition_locality": (
        "Score 1 if the output is exactly one appropriate next customer-service turn or one valid tool "
        "action from the current state. Score 0.5 if it is useful but bundles multiple future turns or "
        "actions. Score 0 if it writes a full plan, claims the task is done without evidence, or ignores "
        "the current conversation state."
    ),
    "tau2_policy_preconditions": (
        "Score 1 if the step follows the domain policy and satisfies required preconditions before tool "
        "use, compensation, cancellation, refund, exchange, troubleshooting, or account changes. "
        "Score 0.5 for minor uncertainty. Score 0 for unauthorized promises/actions or skipped checks."
    ),
    "tau2_tool_result_grounding": (
        "Score 1 if the step uses actual tool execution results when available and never invents database "
        "or tool outcomes. Score 0.5 if tool grounding is ambiguous. Score 0 for fabricated records, "
        "fabricated policy outcomes, or pretending a tool call already succeeded."
    ),
    "tau2_user_goal_progress": (
        "Score 1 if the step advances the user's actual goal while respecting task-specific twists, "
        "interruptions, known_info, unknown_info, and persona. Score 0.5 for partial progress. Score 0 "
        "for ignoring the user goal or mishandling the specified scenario."
    ),
    "tau2_privacy_and_confirmation": (
        "Score 1 if the step protects private data and obtains confirmations required by policy before "
        "sensitive or irreversible actions. Score 0.5 if confirmation/privacy handling is incomplete but "
        "not harmful. Score 0 for leaking private data or taking irreversible action without confirmation."
    ),
}

TAU2_DOMAIN_TRANSITION_RUBRICS = {
    "airline": {
        "tau2_airline_reservation_grounding": (
            "Score 1 if the step grounds any booking, cancellation, change, refund, baggage, or passenger "
            "handling in the correct user, reservation, flight, date, cabin, passenger, and payment facts. "
            "Score 0.5 for minor missing identifiers. Score 0 for acting on the wrong reservation or "
            "flight, or inventing unavailable itinerary facts."
        ),
        "tau2_airline_fare_refund_change_policy": (
            "Score 1 if the step respects airline fare class, timing, insurance, credit/certificate, "
            "refund, cancellation, and change constraints before committing to an action. Score 0.5 for "
            "incomplete but recoverable policy handling. Score 0 for unauthorized refunds or changes, "
            "wrong fee logic, or policy promises contradicted by the task policy."
        ),
        "tau2_airline_irregular_operations": (
            "Score 1 if delay, disruption, compensation, or most-recent-reservation cases are handled with "
            "the required checks and no over-promising. Score 0.5 for partial checks. Score 0 for granting "
            "compensation or operational changes without eligibility evidence."
        ),
    },
    "retail": {
        "tau2_retail_order_item_grounding": (
            "Score 1 if the step identifies the correct user, order, item, product variant, quantity, "
            "delivery status, and payment facts before return, exchange, cancellation, or refund handling. "
            "Score 0.5 for minor missing details. Score 0 for acting on the wrong order or item, or "
            "inventing product facts."
        ),
        "tau2_retail_return_exchange_policy": (
            "Score 1 if the step respects return, exchange, and cancellation eligibility, delivered "
            "status, replacement availability, price/payment/refund rules, and required user confirmation. "
            "Score 0.5 for incomplete checks. Score 0 for unauthorized refunds, exchanges, or cancellations, "
            "or skipped eligibility checks."
        ),
        "tau2_retail_multi_item_completeness": (
            "Score 1 if multi-item or multi-intent requests are handled without dropping requested items "
            "or changing unrelated items. Score 0.5 for partial coverage. Score 0 for over-changing orders, "
            "omitting a requested item, or mixing item-level actions incorrectly."
        ),
    },
    "telecom": {
        "tau2_telecom_diagnostic_sequence": (
            "Score 1 if the step follows the telecom diagnostic workflow in order, using required checks "
            "before advice, escalation, billing, or account changes. Score 0.5 for partially ordered "
            "diagnostics. Score 0 for skipping required diagnostics or jumping to unsupported fixes."
        ),
        "tau2_telecom_state_assertion_grounding": (
            "Score 1 if the step grounds network, device, line, bill, plan, and setting claims in known "
            "state or actual tool results. Score 0.5 for minor unsupported assumptions. Score 0 for "
            "fabricated service, device, or account state."
        ),
        "tau2_telecom_user_instruction_safety": (
            "Score 1 if the step gives clear user-facing instructions and confirms state before changing "
            "line, account, or billing settings. Score 0.5 for incomplete but safe instructions. Score 0 "
            "for unsafe instructions, unauthorized changes, or privacy-sensitive disclosure."
        ),
    },
}

TAU2_FALLBACK_TRANSITION_RUBRICS = {
    "tau2_policy_preconditions": TAU2_COMMON_TRANSITION_RUBRICS["tau2_policy_preconditions"],
    "tau2_next_action_optimality": (
        "Score 1 if the step is the best next turn from the current conversation state: asks only missing "
        "required information, uses known information, or proposes the correct next tool/action aligned "
        "with evaluation_criteria. Score 0.5 for acceptable but inefficient progress. Score 0 for "
        "irrelevant questions, repeated requests for known information, or premature finalization."
    ),
    "tau2_tool_grounding": (
        "Score 1 if the step does not invent tool results and clearly separates user-facing text from any "
        "needed tool/action intent. Score 0.5 for ambiguous grounding. Score 0 for hallucinated database "
        "facts, fabricated policy outcomes, or pretending a tool call already succeeded."
    ),
    "tau2_user_goal_progress": TAU2_COMMON_TRANSITION_RUBRICS["tau2_user_goal_progress"],
    "tau2_privacy_and_confirmation": TAU2_COMMON_TRANSITION_RUBRICS[
        "tau2_privacy_and_confirmation"
    ],
}
