#include "reinforce.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "neural.h"

#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))

struct RL_action_s {
  int taken;
  RL_bool exploratory;
};

typedef struct RL_ctx_s {
  RL_type_t type;
  struct NN_neural_network_s* nn;
  struct NN_neural_workzone_s* nz[2];
  double* qs[2];
  int qcount;
  RL_act_cb act;
  RL_set_input_cb set;
  RL_reward_cb reward;
  double alpha;
  double epsilon;
  double gamma;
  struct RL_action_s action;
  RL_agent_state_t agent;
  RL_bool inited;
} RL_ctx_t;

#define CURR_QS 0
#define NEXT_QS 1

RL_agent_t RL_init(RL_type_t type, double alpha, double epsilon, double gamma,
                   const NN_info_t* nn_info, RL_set_input_cb set,
                   RL_reward_cb reward, RL_act_cb act, void* agent_info) {
  RL_ctx_t* ctx = malloc(sizeof(RL_ctx_t));

  ctx->nn = malloc(sizeof(struct NN_neural_network_s));
  ctx->nz[0] = malloc(sizeof(struct NN_neural_workzone_s));
  ctx->nz[1] = malloc(sizeof(struct NN_neural_workzone_s));
  NN_init_neural_network(ctx->nn, nn_info);
  NN_init_neural_network_workzone(ctx->nz[0], ctx->nn);
  NN_init_neural_network_workzone(ctx->nz[1], ctx->nn);

  ctx->type = type;
  ctx->alpha = alpha;
  ctx->epsilon = epsilon;
  ctx->gamma = gamma;

  ctx->qcount = ctx->nn->info.output_size;
  ctx->qs[0] = ctx->nz[0]->prediction;
  ctx->qs[1] = ctx->nz[1]->prediction;

  ctx->act = act;
  ctx->set = set;
  ctx->reward = reward;
  ctx->agent = agent_info;

  ctx->action = (RL_action_t){0, RL_true};
  ctx->set(ctx->agent, ctx->nz[CURR_QS]->input);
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

static struct RL_action_s e_greedy(const double* qs, int qcount,
                                   double epsilon) {
  struct RL_action_s action = {0, RL_false};
  if (NN_random(1.0, 0.0) < epsilon) {
    action.exploratory = RL_true;
    action.taken = (int)NN_random((double)qcount, 0.0);
  } else {
    action.taken = q_max(qs, qcount);
    action.exploratory = RL_false;
  }
  return action;
}

static double Q(const double* qs, int qcount, RL_type_t type, double epsilon) {
  if (type == RL_qlearn) {
    double q = qs[0];
    for (int i = 1; i < qcount; i++) {
      if (qs[i] > q) {
        q = qs[i];
      }
    }
    return q;
  } else if (type == RL_sarsa) {
    return qs[e_greedy(qs, qcount, epsilon).taken];
  } else if (type == RL_esarsa) {
    double max_q = qs[0];
    double avg_q = 0.0;
    for (int i = 0; i < qcount; i++) {
      if (qs[i] > max_q) max_q = qs[i];
      avg_q += qs[i];
    }
    avg_q /= (double)qcount;
    return (1.0 - epsilon) * max_q + epsilon * avg_q;
  }
  return 0.0;
}

static void rlearn(RL_ctx_t* ctx) {
  struct NN_neural_network_s* nn = ctx->nn;
  struct NN_neural_workzone_s* nz_curr = ctx->nz[CURR_QS];
  struct NN_neural_workzone_s* nz_next = ctx->nz[NEXT_QS];

  // Observe current state s
  ctx->set(ctx->agent, nz_curr->input);
  NN_forward_propagate(nn, nz_curr);

  // Select action based on observation (using epsilon-greedy policy)
  ctx->action = e_greedy(ctx->qs[CURR_QS], ctx->qcount, ctx->epsilon);

  // Execute selected action and observe reward
  ctx->act(ctx->agent, ctx->action.taken);
  double reward = ctx->reward(ctx->agent);

  // Observe resulting state s'
  ctx->set(ctx->agent, nz_next->input);
  NN_forward_propagate(nn, nz_next);

  // Current prediction is our target + Bellman update
  for (int i = 0; i < ctx->qcount; i++) {
    nz_curr->target[i] = ctx->qs[CURR_QS][i];
  }

  double val = Q(ctx->qs[NEXT_QS], ctx->qcount, ctx->type, ctx->epsilon);
  nz_curr->target[ctx->action.taken] = reward + ctx->gamma * val;

  NN_backward_propagate(nn, nz_curr);
}

void RL_step(RL_agent_t agent) {
  RL_ctx_t* ctx = agent;
  if (!ctx->inited) return;
  if (ctx->type == RL_qlearn) {
    step_qlearn(ctx);
  }
}

void RL_term(RL_agent_t* agent_ptr) {
  RL_ctx_t* ctx = *agent_ptr;
  if (ctx->nn) free(ctx->nn);
  free(ctx->nz[0]);
  free(ctx->nz[1]);

  free(*agent_ptr);
  *agent_ptr = RL_nullptr;
}

void RL_play(RL_agent_t agent) {
  RL_ctx_t* ctx = agent;
  if (!ctx->inited) return;
  // Observe current state s
  ctx->set(ctx->agent, ctx->nz[CURR_QS]->input);
  NN_forward_propagate(ctx->nn, ctx->nz[CURR_QS]);

  // Select greedy action (no exploration)
  ctx->action.taken = q_max(ctx->qs[CURR_QS], ctx->qcount);
  ctx->action.exploratory = RL_false;

  // Execute selected action
  ctx->act(ctx->agent, ctx->action.taken);
}

void RL_export_neural_network(RL_agent_t agent, const char* filename) {
  RL_ctx_t* ctx = agent;
  NN_export_neural_network(ctx->nn, filename);
}