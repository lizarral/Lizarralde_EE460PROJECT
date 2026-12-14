# File that was run in the terminal in order to train the CNN with the help of an AI agent.
# The results folder must be changed as runs are performed in order for all models to stay
# documented!
# First I ask for the API key if it's not already available
if [ -z "${OPENROUTER_API_KEY:-}" ]; then
    read -r -s -p "OpenRouter API key: " OPENROUTER_API_KEY
    echo
fi
export OPENROUTER_API_KEY
python3 -u landmark_detection/optimize_cnn.py \
  --output models/agent_run_02 \
  --max-trials 2 \
  --budget-minutes 90