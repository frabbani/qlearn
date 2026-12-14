#include "reinforce.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neural.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

typedef struct RL_ctx_s {
  RL_type_t type;
  NN_neural_network_t* nn;
  double* qs[2];
  int qcount;
  RL_act_cb act;
  RL_set_input_cb set;
  RL_reward_cb reward;
  double alpha;
  double epsilon;
  double gamma;
  RL_action_t action;
  RL_agent_state_t agent;
  RL_bool inited;
} RL_ctx_t;

#define CURR_QS 0
#define NEXT_QS 1

RL_agent_t RL_init(RL_type_t type, double alpha, double epsilon, double gamma,
                   const NN_info_t* nn_info, RL_set_input_cb set,
                   RL_reward_cb reward, RL_act_cb act, void* agent_info) {
  RL_ctx_t* ctx = malloc(sizeof(RL_ctx_t));

  ctx->nn = malloc(sizeof(NN_neural_network_t));
  NN_info_t info;
  memcpy(&info, nn_info, sizeof(NN_info_t));
  info.input_size += 2;  // action
  NN_init_neural_network(ctx->nn, &info);

  ctx->type = type;
  ctx->alpha = alpha;
  ctx->epsilon = epsilon;
  ctx->gamma = gamma;

  ctx->qcount = ctx->nn->info.output_size;
  ctx->qs[0] = malloc(sizeof(double) * ctx->qcount);
  ctx->qs[1] = malloc(sizeof(double) * ctx->qcount);

  ctx->act = act;
  ctx->set = set;
  ctx->reward = reward;
  ctx->agent = agent_info;

  ctx->action = (RL_action_t){0, RL_true};
  ctx->nn->input[0] = (double)ctx->action.exploratory;
  ctx->nn->input[1] = (double)ctx->action.taken;
  ctx->set(ctx->agent, &ctx->nn->input[2]);
  ctx->inited = RL_true;
  return ctx;
}

static int q_min(const double* qs, int qcount) {
  int best = 0;
  double q = qs[0];
  for (int i = 1; i < qcount; i++) {
    if (qs[i] < q) {
      best = i;
      q = qs[i];
    }
  }
  return best;
}

static int q_max(const double* qs, int qcount) {
  int best = 0;
  double q = qs[0];
  for (int i = 1; i < qcount; i++) {
    if (qs[i] > q) {
      best = i;
      q = qs[i];
    }
  }
  return best;
}

static int qs_avg(const double* qs, int qcount) {
  double sum = 0.0;
  for (int i = 0; i < qcount; i++) {
    sum += qs[i];
  }
  return (int)(sum / qcount);
}

static RL_bool qs_info(const double* qs, int qcount, int* min_idx, int* max_idx,
                       double* avg) {
  if (!qs || qcount <= 0) return RL_false;
  int best_min, best_max;
  double avg_;
  best_min = best_max = 0;
  avg_ = 0.0f;
  for (int i = 1; i < qcount; i++) {
    if (qs[i] < qs[best_min]) best_min = i;
    if (qs[i] > qs[best_max]) best_max = i;
    avg_ += qs[i];
  }
  avg_ /= (double)qcount;
  if (min_idx) *min_idx = best_min;
  if (max_idx) *max_idx = best_max;
  if (avg) {
    *avg = avg_;
  }
  return RL_true;
}

static RL_action_t e_greedy(const double* qs, int qcount, double epsilon) {
  RL_action_t action = {0, RL_false};
  if (NN_random(1.0, 0.0) < epsilon) {
    action.exploratory = RL_true;
    action.taken = (int)NN_random((double)qcount, 0.0);
  } else {
    action.taken = q_max(qs, qcount);
    action.exploratory = RL_false;
  }
  return action;
}

void RL_step(RL_agent_t agent) {
  RL_ctx_t* ctx = agent;
  NN_neural_network_t* nn = ctx->nn;
  if (!ctx->inited) return;

  ctx->nn->input[0] = (double)ctx->action.exploratory;
  ctx->nn->input[1] = (double)ctx->action.taken;
  ctx->set(ctx->agent, &nn->input[2]);

  NN_forward_propagate(nn);
  for (int i = 0; i < ctx->qcount; i++) {
    ctx->qs[CURR_QS][i] = nn->output_layer.neurons[i].value;
  }
  RL_action_t last_action = ctx->action;
  ctx->action = e_greedy(ctx->qs[CURR_QS], ctx->qcount, ctx->epsilon);

  ctx->act(ctx->agent, ctx->action.taken);
  double reward = ctx->reward(ctx->agent);

  nn->input[0] = (double)ctx->action.exploratory;
  nn->input[1] = (double)ctx->action.taken;
  ctx->set(ctx->agent, &nn->input[2]);

  NN_forward_propagate(nn);
  for (int i = 0; i < ctx->qcount; i++) {
    ctx->qs[NEXT_QS][i] = nn->output_layer.neurons[i].value;
  }

  double target = 0.0;
  for (int i = 0; i < ctx->qcount; i++) nn->target[i] = ctx->qs[CURR_QS][i];

  //   if (RL_sarsa == ctx->type) {
  //     target =
  //         reward + ctx->gamma * ctx->qs[NEXT_QS][ctx->action.taken];  //
  //         SARSA
  //     nn->target[ctx->action.taken] +=
  //         ctx->alpha * (target - ctx->qs[CURR_QS][ctx->action.taken]);
  //   }
  if (RL_qlearn == ctx->type) {
    int best = q_max(ctx->qs[NEXT_QS], ctx->qcount);
    target = reward + ctx->gamma * ctx->qs[NEXT_QS][best];  // Q-Learning
    nn->target[ctx->action.taken] +=
        ctx->alpha * (target - ctx->qs[CURR_QS][ctx->action.taken]);
  }
  NN_backward_propagate(nn);
}

void RL_term(RL_agent_t* agent_ptr) {
  RL_ctx_t* ctx = *agent_ptr;
  if (ctx->nn) free(ctx->nn);

  if (ctx->qs[0]) free(ctx->qs[0]);
  if (ctx->qs[1]) free(ctx->qs[1]);

  free(*agent_ptr);
  *agent_ptr = RL_nullptr;
}

void RL_export_neural_network(RL_agent_t agent, const char* filename) {
  RL_ctx_t* ctx = agent;
  NN_export_neural_network(ctx->nn, filename);
}