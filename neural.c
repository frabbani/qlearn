#include "neural.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mtwister.h"

#define CLAMP(v, l, h)                 \
  {                                    \
    v = v<(l) ? (l) : v>(h) ? (h) : v; \
  }

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"

static MTRand mt_rand;
int mt_inited = 0;

void NN_seed_random(unsigned long seed) {
  mt_rand = seedRand(seed);
  mt_inited = 1;
}

double NN_random(double scale, double offset) {
  if (!mt_inited) {
    mt_rand = seedRand(123);
    mt_inited = 1;
  }
  return genRand(&mt_rand) * scale + offset;
}

double NN_random_closed(double scale, double offset) {
  if (!mt_inited) {
    mt_rand = seedRand(123);
    mt_inited = 1;
  }
  return genRandClosed(&mt_rand) * scale + offset;
}

double sigmoid_act(double x) { return 1.0 / (1.0 + exp(-x)); }

double sigmoid_deriv(double x) { return x * (1 - x); }

double tanh_act(double x) { return tanh(x); }

double tanh_deriv(double x) {
  // 1 - tanh(x)^2, assume x is x = tanh(y)
  return 1.0 - x * x;
}

double relu_act(double x) { return fmax(0.0, x); }

double relu_deriv(double x) { return x > 0 ? 1.0 : 0.0; }

double leaky_relu_act(double x, double alpha) { return x > 0 ? x : alpha * x; }

double leaky_relu_deriv(double x, double alpha) { return x > 0 ? 1.0 : alpha; }

static double act_func(double x, NN_activation_type_t type) {
  switch (type) {
    case (NN_sigmoid):
      return sigmoid_act(x);
    case (NN_tanh):
      return tanh_act(x);
    case (NN_relu):
      return relu_act(x);
    case (NN_leakyrelu):
      return leaky_relu_act(x, 0.01);
    case (NN_linear):
      return x;
  }
  return x;  //???
}

static double act_deriv(double x, NN_activation_type_t type) {
  switch (type) {
    case (NN_sigmoid):
      return sigmoid_deriv(x);
    case (NN_tanh):
      return tanh_deriv(x);
    case (NN_relu):
      return relu_deriv(x);
    case (NN_leakyrelu):
      return leaky_relu_deriv(x, 0.01);
    case (NN_linear):
      return 1.0;
  }
  return x;  //???
}

static void init_neuron(struct NN_neuron_s* neuron, int n) {
  for (int i = 0; i < n; i++) neuron->weights[i] = NN_random(2.0, -1.0);
  neuron->bias = 0.0;
}

static void init_neural_layer(struct NN_neural_layer_s* layer,
                              NN_activation_type_t activation, int size,
                              struct NN_neural_layer_s* feed, int is_output) {
  layer->type = is_output ? NN_output : NN_hidden;
  layer->activation = activation;
  layer->size = size;
  CLAMP(layer->size, 1, NN_MAX_NEURONS);
  layer->feed = feed;
  if (layer->feed) {
    for (int i = 0; i < layer->size; i++) {
      init_neuron(&layer->neurons[i], feed->size);
    }
  }
}

static void init_neural_first_hidden_layer(struct NN_neural_layer_s* layer,
                                           NN_activation_type_t activation,
                                           int size, int input_size) {
  layer->type = NN_first;
  layer->activation = activation;
  layer->size = size;
  CLAMP(layer->size, 1, NN_MAX_NEURONS);
  layer->input.size = input_size;
  layer->input.values = NULL;
  for (int i = 0; i < layer->size; i++)
    init_neuron(&layer->neurons[i], input_size);
}

static void init_neural_layer_state(struct NN_neural_layer_state_s* layer_state,
                                    const struct NN_neural_layer_s* layer) {
  layer_state->size = layer->size;
  layer_state->type = layer->type;
  for (int i = 0; i < layer->size; i++) {
    layer_state->neurons[i].value = 0.0;
    layer_state->neurons[i].value_pre = 0.0;
    layer_state->neurons[i].delta = 0.0;
  }
  layer_state->input.size = 0;
  layer_state->input.values = NULL;
}

static void neural_layer_state_propagate(
    const struct NN_neural_layer_s* layer,
    struct NN_neural_layer_state_s* layer_state) {
  for (int i = 0; i < layer->size; i++) {
    const struct NN_neuron_s* neuron = &layer->neurons[i];
    layer_state->neurons[i].value_pre = neuron->bias;
    if (layer->type == NN_first) {
      for (int j = 0; j < layer->input.size; j++)
        layer_state->neurons[i].value_pre +=
            neuron->weights[j] * layer_state->input.values[j];
    } else {
      for (int j = 0; j < layer->feed->size; j++)
        layer_state->neurons[i].value_pre +=
            neuron->weights[j] * layer_state->feed->neurons[j].value;
    }
    layer_state->neurons[i].value =
        act_func(layer_state->neurons[i].value_pre, layer->activation);
  }
}

void NN_init_neural_network(struct NN_neural_network_s* nn,
                            const NN_info_t* params) {
  nn->info.hidden_layers_size = params->hidden_layers_size;
  CLAMP(nn->info.hidden_layers_size, 1, NN_MAX_HIDDEN_LAYERS);
  nn->info.input_size = params->input_size;
  CLAMP(nn->info.input_size, 1, NN_MAX_NEURONS);
  nn->info.output_size = params->output_size;
  CLAMP(nn->info.output_size, 1, NN_MAX_NEURONS);
  for (int i = 0; i < nn->info.hidden_layers_size; i++) {
    nn->info.neurons_per[i] = params->neurons_per[i];
    CLAMP(nn->info.neurons_per[i], 1, NN_MAX_NEURONS);
  }

  nn->info.activation = params->activation;
  nn->info.learning_rate = fabs(params->learning_rate);
  nn->info.l2_decay = fabs(params->l2_decay);

  init_neural_first_hidden_layer(&nn->hidden_layers[0], nn->info.activation,
                                 nn->info.neurons_per[0], nn->info.input_size);

  int nls = nn->info.hidden_layers_size;
  for (int i = 1; i < nls; i++) {
    init_neural_layer(&nn->hidden_layers[i], nn->info.activation,
                      nn->info.neurons_per[i], &nn->hidden_layers[i - 1], 0);
  }
  init_neural_layer(&nn->output_layer, NN_linear, nn->info.output_size,
                    &nn->hidden_layers[nls - 1], 1);
}

void NN_init_neural_network_workzone(struct NN_neural_workzone_s* nz,
                                     const struct NN_neural_network_s* nn) {
  nz->nn = nn;
  init_neural_layer_state(&nz->hidden_layers[0], &nn->hidden_layers[0]);
  nz->hidden_layers[0].input.size = nn->info.input_size;
  nz->hidden_layers[0].input.values = nz->input;
  for (int i = 1; i < nn->info.hidden_layers_size; i++) {
    init_neural_layer_state(&nz->hidden_layers[i], &nn->hidden_layers[i]);
    nz->hidden_layers[i].feed = &nz->hidden_layers[i - 1];
  }
  init_neural_layer_state(&nz->output_layer, &nn->output_layer);
  nz->output_layer.feed = &nz->hidden_layers[nn->info.hidden_layers_size - 1];
  for (int i = 0; i < nn->info.input_size; i++)
    nz->input[i] = nz->input_grad[i] = 0.0;
  for (int i = 0; i < nn->info.output_size; i++)
    nz->target[i] = nz->prediction[i] = 0.0;
}

int NN_forward_propagate(const struct NN_neural_network_s* nn,
                         struct NN_neural_workzone_s* nz) {
  if (nz->nn != nn) return -1;
  for (int i = 0; i < nn->info.hidden_layers_size; i++) {
    neural_layer_state_propagate(&nn->hidden_layers[i], &nz->hidden_layers[i]);
  }
  neural_layer_state_propagate(&nn->output_layer, &nz->output_layer);
  for (int i = 0; i < nn->info.output_size; i++)
    nz->prediction[i] = nz->output_layer.neurons[i].value;
  return 0;
}

int NN_backward_propagate(struct NN_neural_network_s* nn,
                          struct NN_neural_workzone_s* nz) {
  if (nz->nn != nn) return -1;
  double learning_rate = nn->info.learning_rate;
  double lambda = nn->info.l2_decay;

  int output_size = nn->output_layer.size;
  // calculate output layer errors and gradients
  struct NN_neural_layer_s* output_layer = &nn->output_layer;
  struct NN_neural_layer_state_s* output_state_layer = &nz->output_layer;
  struct NN_neuron_state_s* output_state_neurons = output_state_layer->neurons;

  // compute output layer error
  for (int i = 0; i < output_size; i++) {
    double value = output_state_neurons[i].value;
    output_state_neurons[i].delta =
        (value - nz->target[i]) * act_deriv(value, output_layer->activation);
  }

  // compute hidden layers error
  struct NN_neural_layer_s* next_layer = output_layer;
  struct NN_neuron_s* next_neurons = next_layer->neurons;
  struct NN_neural_layer_state_s* next_state_layer = output_state_layer;
  for (int l = nn->info.hidden_layers_size - 1; l >= 0; l--) {
    struct NN_neural_layer_s* curr_layer = &nn->hidden_layers[l];
    struct NN_neural_layer_state_s* curr_state_layer = &nz->hidden_layers[l];
    struct NN_neuron_state_s* curr_state_neurons = curr_state_layer->neurons;

    for (int i = 0; i < curr_layer->size; i++) {
      double sum = 0.0;
      for (int j = 0; j < next_layer->size; j++)
        sum += next_state_layer->neurons[j].delta * next_neurons[j].weights[i];
      curr_state_neurons[i].delta =
          sum * act_deriv(curr_state_neurons[i].value, curr_layer->activation);
    }
    next_layer = curr_layer;
    next_neurons = curr_layer->neurons;
    next_state_layer = curr_state_layer;
  }

  // input gradient
  // next_layer = &nn->hidden_layers[0];
  // next_state_layer = &nz->hidden_layers[0];
  for (int i = 0; i < nn->info.input_size; i++) {
    nz->input_grad[i] = 0.0;
    for (int j = 0; j < next_state_layer->size; j++)
      nz->input_grad[i] += next_state_layer->neurons[j].delta *
                           next_layer->neurons[j].weights[i];
  }

  // update output layer weights and biases

  struct NN_neural_layer_s* last_hidden_layer = output_layer->feed;
  struct NN_neural_layer_state_s* last_hidden_state_layer =
      output_state_layer->feed;
  struct NN_neuron_s* last_hidden_neurons = last_hidden_layer->neurons;
  struct NN_neuron_state_s* last_hidden_state_neurons =
      last_hidden_state_layer->neurons;
  for (int i = 0; i < output_size; i++) {
    for (int j = 0; j < last_hidden_layer->size; j++)
      output_layer->neurons[i].weights[j] -=
          learning_rate * (output_state_layer->neurons[i].delta *
                               last_hidden_state_neurons[j].value +
                           lambda * output_layer->neurons[i].weights[j]);
    output_layer->neurons[i].bias -=
        learning_rate * output_state_layer->neurons[i].delta;
  }

  next_layer = output_layer;
  next_state_layer = output_state_layer;
  for (int l = nn->info.hidden_layers_size - 1; l >= 0; l--) {
    struct NN_neural_layer_s* curr_layer =
        &nn->hidden_layers[l];  // next_layer->feed
    struct NN_neural_layer_state_s* curr_state_layer = &nz->hidden_layers[l];
    // update weights and bias
    for (int i = 0; i < curr_layer->size; i++) {
      struct NN_neuron_s* neuron = &curr_layer->neurons[i];
      struct NN_neuron_state_s state_neuron = curr_state_layer->neurons[i];
      neuron->bias -= learning_rate * state_neuron.delta;

      if (curr_layer->type != NN_first) {  // feed is previous layer
        struct NN_neural_layer_s* prev_layer = curr_layer->feed;
        struct NN_neural_layer_state_s* prev_state_layer =
            curr_state_layer->feed;

        for (int j = 0; j < prev_layer->size; j++) {
          neuron->weights[j] -=
              learning_rate *
              (state_neuron.delta * prev_state_layer->neurons[j].value +
               lambda * neuron->weights[j]);
        }

      } else if (curr_layer->type == NN_first) {  // feed in the input
        for (int j = 0; j < nn->info.input_size; j++) {
          neuron->weights[j] -=
              learning_rate *
              (state_neuron.delta * nz->input[j] + lambda * neuron->weights[j]);
        }
      }
    }
    next_layer = curr_layer;
    next_state_layer = curr_state_layer;
  }
}

double NN_train_neural_network(struct NN_neural_network_s* nn,
                               struct NN_neural_workzone_s* nz) {
  NN_forward_propagate(nn, nz);
  NN_backward_propagate(nn, nz);
  double mse = 0.0f;
  for (int j = 0; j < nn->info.output_size; j++) {
    double delta = nz->prediction[j] - nz->target[j];
    mse += delta * delta;
  }
  return mse / (double)nn->info.output_size;
}
/*
static void neural_layer_propagate(struct NN_neural_layer_s* layer) {
  for (int i = 0; i < layer->size; i++) {
    struct NN_neuron_s* neuron = &layer->neurons[i];
    neuron->value_pre = neuron->bias;
    if (layer->type == NN_first) {
      for (int j = 0; j < layer->input.size; j++)
        neuron->value_pre += neuron->weights[j] * layer->input.values[j];
    } else {
      for (int j = 0; j < layer->feed->size; j++)
        neuron->value_pre += neuron->weights[j] * layer->feed->neurons[j].value;
    }
    neuron->value = act_func(neuron->value_pre, layer->activation);
  }
}

void NN_forward_propagate(struct NN_neural_network_s* nn) {
  for (int i = 0; i < nn->info.hidden_layers_size; i++) {
    neural_layer_propagate(&nn->hidden_layers[i]);
  }
  neural_layer_propagate(&nn->output_layer);
  for (int i = 0; i < nn->info.output_size; i++)
    nn->prediction[i] = nn->output_layer.neurons[i].value;
}

// the effing meat and potatoes of this whol thing
void NN_backward_propagate(struct NN_neural_network_s* nn) {
  double learning_rate = nn->info.learning_rate;
  double lambda = nn->info.l2_decay;

  int output_size = nn->info.output_size;
  // calculate output layer errors and gradients
  struct NN_neural_layer_s* output_layer = &nn->output_layer;
  struct NN_neuron_s* output_neurons = output_layer->neurons;

  / * double mse = 0.0;
  for (int i = 0; i < output_size; i++) {
    double error = output_neurons[i].value - nn->target[i];
    mse += error * error;
  }
  * /

// compute output layer error
for (int i = 0; i < output_size; i++)
  output_neurons[i].delta = output_neurons[i].value - nn->target[i];

// compute hidden layers error
struct NN_neural_layer_s* next_layer = output_layer;
for (int l = nn->info.hidden_layers_size - 1; l >= 0; l--) {
  struct NN_neural_layer_s* curr_layer = &nn->hidden_layers[l];
  struct NN_neuron_s* curr_neurons = curr_layer->neurons;
  struct NN_neuron_s* next_neurons = next_layer->neurons;

  for (int i = 0; i < curr_layer->size; i++) {
    double sum = 0.0;
    for (int j = 0; j < next_layer->size; j++)
      sum += next_neurons[j].delta * next_neurons[j].weights[i];
    curr_neurons[i].delta =
        sum * act_deriv(curr_neurons[i].value, nn->info.activation);
  }
  next_layer = curr_layer;
}

// input gradient
next_layer = &nn->hidden_layers[0];
for (int i = 0; i < nn->info.input_size; i++) {
  nn->input_grad[i] = 0.0;
  for (int j = 0; j < next_layer->size; j++)
    nn->input_grad[i] +=
        next_layer->neurons[j].delta * next_layer->neurons[j].weights[i];
}

// update output layer weights and biases

struct NN_neural_layer_s* last_hidden_layer = output_layer->feed;
struct NN_neuron_s* last_hidden_neurons = last_hidden_layer->neurons;
for (int i = 0; i < output_size; i++) {
  for (int j = 0; j < last_hidden_layer->size; j++)
    output_neurons[i].weights[j] -=
        learning_rate *
        (output_neurons[i].delta * last_hidden_neurons[j].value +
         lambda * output_neurons[i].weights[j]);
  output_neurons[i].bias -= learning_rate * output_neurons[i].delta;
}

next_layer = output_layer;
for (int l = nn->info.hidden_layers_size - 1; l >= 0; l--) {
  struct NN_neural_layer_s* curr_layer =
      &nn->hidden_layers[l];  // next_layer->feed

  // update weights and bias
  for (int i = 0; i < curr_layer->size; i++) {
    struct NN_neuron_s* neuron = &curr_layer->neurons[i];
    neuron->bias -= learning_rate * neuron->delta;

    if (curr_layer->type != NN_first) {  // feed is previous layer
      struct NN_neural_layer_s* prev_layer = curr_layer->feed;
      for (int j = 0; j < prev_layer->size; j++) {
        neuron->weights[j] -=
            learning_rate * (neuron->delta * prev_layer->neurons[j].value +
                             lambda * neuron->weights[j]);
      }
    } else if (curr_layer->type == NN_first) {  // feed in the input
      for (int j = 0; j < nn->info.input_size; j++) {
        neuron->weights[j] -= learning_rate * (neuron->delta * nn->input[j] +
                                               lambda * neuron->weights[j]);
      }
    }
  }
  next_layer = curr_layer;
}
}

double NN_train_neural_network(struct NN_neural_network_s* nn) {
  NN_forward_propagate(nn);
  NN_backward_propagate(nn);
  double mse = 0.0f;
  for (int j = 0; j < nn->info.output_size; j++) {
    double delta = nn->prediction[j] - nn->target[j];
    mse += delta * delta;
  }
  return mse / (double)nn->info.output_size;
}
*/

void NN_export_neural_network(struct NN_neural_network_s* nn,
                              const char* filename) {
  FILE* fp = fopen(filename, "w");
  if (!fp) return;
  fprintf(fp, "AC %d\n", nn->info.activation);
  fprintf(fp, "L2 %+.17g\n", nn->info.l2_decay);
  fprintf(fp, "LR %+.17g\n", nn->info.learning_rate);
  fprintf(fp, "NI %d\n", nn->info.input_size);
  fprintf(fp, "NO %d\n", nn->info.output_size);
  fprintf(fp, "NH %d\n", nn->info.hidden_layers_size);
  for (int i = 0; i < nn->info.hidden_layers_size; i++) {
    fprintf(fp, "HID:\n");
    int feed_size =
        (i == 0) ? nn->info.input_size : nn->hidden_layers[i - 1].size;
    for (int j = 0; j < nn->hidden_layers[i].size; j++) {
      for (int k = 0; k < feed_size; k++)
        fprintf(fp, "W:%+.17g ", nn->hidden_layers[i].neurons[j].weights[k]);
      fprintf(fp, "B:%+.17g\n", nn->hidden_layers[i].neurons[j].bias);
    }
  }
  fprintf(fp, "OUT:\n");
  for (int j = 0; j < nn->output_layer.size; j++) {
    for (int k = 0; k < nn->output_layer.feed->size; k++)
      fprintf(fp, "W:%.17g ", nn->output_layer.neurons[j].weights[k]);
    fprintf(fp, "B:%.17g\n", nn->output_layer.neurons[j].bias);
  }

  fclose(fp);
}

static void read_neuron_values(struct NN_neuron_s* neuron, const char* str) {
  int w = 0;
  neuron->bias = 0.0;  // Default in case B: isn't found

  char tmp[8 * 1024];
  strcpy(tmp, str);
  char* tok = strtok(tmp, " ");
  while (tok) {
    if (tok[0] == 'W' && tok[1] == ':') neuron->weights[w++] = atof(tok + 2);
    if (tok[0] == 'B' && tok[1] == ':') neuron->bias = atof(tok + 2);
    tok = strtok(NULL, " \n");
  }
}

void NN_import_neural_network(struct NN_neural_network_s** nn,
                              const char* filename) {
  if (!nn) return;

  if (*nn) {
    free(*nn);
    *nn = NULL;
  }

  FILE* fp = fopen(filename, "r");
  if (!fp) return;
  char line[8 * 1024];

  NN_info_t info;
  memset(&info, 0, sizeof(NN_info_t));

  while (fgets(line, sizeof(line), fp)) {
    if (0 == strncmp(line, "AC", 2)) {
      sscanf(line, "AC %d", (int*)&info.activation);
    } else if (0 == strncmp(line, "L2", 2)) {
      sscanf(line, "L2 %lg", &info.l2_decay);
    } else if (0 == strncmp(line, "LR", 2)) {
      sscanf(line, "LR %lg", &info.learning_rate);
    } else if (0 == strncmp(line, "NI", 2)) {
      sscanf(line, "NI %d", &info.input_size);
    } else if (0 == strncmp(line, "NO", 2)) {
      sscanf(line, "NO %d", &info.output_size);
    } else if (0 == strncmp(line, "HID:", 4)) {
      info.hidden_layers_size++;
    }
  }
  fseek(fp, 0, SEEK_SET);
  int l = -1;
  while (fgets(line, sizeof(line), fp)) {
    if (0 == strncmp(line, "OUT:", 4)) break;
    if (0 == strncmp(line, "HID:", 4)) {
      l++;
      info.neurons_per[l] = 0;
    } else if ('W' == line[0])
      info.neurons_per[l]++;
  }
  fseek(fp, 0, SEEK_SET);

  *nn = (struct NN_neural_network_s*)malloc(sizeof(struct NN_neural_network_s));
  struct NN_neural_network_s* network = *nn;
  NN_init_neural_network(network, &info);

  l = -1;
  int n = 0;
  while (fgets(line, sizeof(line), fp)) {
    if (0 == strncmp(line, "OUT:", 4)) break;
    if (0 == strncmp(line, "HID:", 4)) {
      l++;
      n = 0;
    } else if ('W' == line[0])
      read_neuron_values(&(*nn)->hidden_layers[l].neurons[n++], line);
  }
  n = 0;
  while (fgets(line, sizeof(line), fp)) {
    if ('W' == line[0])
      read_neuron_values(&(*nn)->output_layer.neurons[n++], line);
  }

  fclose(fp);
}

#pragma GCC diagnostic pop
