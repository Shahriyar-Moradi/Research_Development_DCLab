const scenarioCatalog = {
  "renewal": {
    "title": "Renewal outreach",
    "question": "Which accounts should Sales call this week?",
    "target": "Non-renewal by expiry, scored seven days earlier",
    "trap": "Cancellation reason appears after the decision. Non-renewal and explicit cancellation are different outcomes.",
    "investigation": "Fit a usage-only risk model",
    "alternative": "Test whether earlier support tickets improve the risk model",
    "capacity": "Confirm weekly calling capacity",
    "offer": "Reserve retention credit",
    "risk": "A high risk score does not establish that a call will prevent churn."
  },
  "delivery": {
    "title": "Dinner rush ETA",
    "question": "What delivery time can we quote when a dinner order is dispatched?",
    "target": "Minutes from dispatch to arrival",
    "trap": "Actual courier arrival and final trip duration are only available after dispatch.",
    "investigation": "Estimate travel time from route distance",
    "alternative": "Include the kitchen queue known at dispatch",
    "capacity": "Check available couriers",
    "offer": "Review the customer-facing time estimate",
    "risk": "A point estimate can understate delays on busy evenings."
  },
  "price": {
    "title": "Price experiment",
    "question": "Can a 5% increase protect revenue per offer?",
    "target": "Revenue per exposed customer in a randomized pilot",
    "trap": "Keep non-buyers in each arm. Purchase-only averages hide changes in demand.",
    "investigation": "Compare revenue per exposure",
    "alternative": "Estimate uncertainty around the revenue difference",
    "capacity": "Confirm the pilot exposure limit",
    "offer": "Review pricing and customer consent",
    "risk": "Sampling uncertainty can reverse the apparent revenue advantage."
  }
};
