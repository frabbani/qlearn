#pragma once

#ifdef __cplusplus
extern "C" {
#endif

#define NN_MAX_NEURONS 128
#define NN_MAX_HIDDEN_LAYERS 16

typedef enum NN_layer_type_e { NN_first, NN_hidden, NN_output } NN_layer_type_t;
typedef enum {
  NN_sigmoid = 0,
  NN_linear,
  NN_tanh,
  NN_relu,
  NN_leakyrelu,
} NN_activation_type_t;

struct NN_neuron_s {
  double weights[NN_MAX_NEURONS];
  double bias;
};

struct NN_neural_layer_s {
  int size;
  NN_layer_type_t type;
  NN_activation_type_t activation;
  // NN_activation_type_t output_activation;
  struct NN_neuron_s neurons[NN_MAX_NEURONS];
  union {
    struct NN_neural_layer_s* feed;
    struct {
      int size;
      const double* values;
    } input;
  };
};

typedef struct NN_info_s {
  NN_activation_type_t activation;
  double learning_rate;
  double l2_decay;
  int input_size;
  int output_size;
  int hidden_layers_size;
  int neurons_per[NN_MAX_HIDDEN_LAYERS];
} NN_info_t;

struct NN_neural_network_s {
  NN_info_t info;
  struct NN_neural_layer_s hidden_layers[NN_MAX_HIDDEN_LAYERS];
  struct NN_neural_layer_s output_layer;
};

struct NN_neuron_state_s {
  double value;
  double value_pre;
  double delta;
};

struct NN_neural_layer_state_s {
  int size;
  NN_layer_type_t type;
  struct NN_neuron_state_s neurons[NN_MAX_NEURONS];
  union {
    struct NN_neural_layer_state_s* feed;
    struct {
      int size;
      const double* values;
    } input;
  };
};

struct NN_neural_workzone_s {
  const struct NN_neural_network_s* nn;
  double input[NN_MAX_NEURONS];       // input values
  double input_grad[NN_MAX_NEURONS];  // input gradient is linear

  struct NN_neural_layer_state_s hidden_layers[NN_MAX_HIDDEN_LAYERS];
  struct NN_neural_layer_state_s output_layer;

  double target[NN_MAX_NEURONS];
  double prediction[NN_MAX_NEURONS];
};

void NN_seed_random(unsigned long seed);
double NN_random(double scale,
                 double offset);  // open range [offset, offset + scale)

double NN_random_closed(
    double scale,
    double offset);  // closed range [offset, offset + scale]

void NN_init_neural_network(struct NN_neural_network_s* nn,
                            const NN_info_t* params);
void NN_export_neural_network(struct NN_neural_network_s* nn,
                              const char* filename);
void NN_import_neural_network(struct NN_neural_network_s** nn,
                              const char* filename);

void NN_init_neural_network_workzone(struct NN_neural_workzone_s* nz,
                                     const struct NN_neural_network_s* nn);

int NN_forward_propagate(const struct NN_neural_network_s* nn,
                         struct NN_neural_workzone_s* nz);

int NN_backward_propagate(struct NN_neural_network_s* nn,
                          struct NN_neural_workzone_s* nz);

double NN_train_neural_network(struct NN_neural_network_s* nn,
                               struct NN_neural_workzone_s* nz);

// void NN_forward_propagate(struct NN_neural_network_s* nn);
//  void NN_backward_propagate(struct NN_neural_network_s* nn);
//  double NN_train_neural_network(struct NN_neural_network_s* nn);

#ifdef __cplusplus
}
#endif
