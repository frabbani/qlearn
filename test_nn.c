#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "neural.h"

// void print_neural_layer(const struct NN_neural_layer_s* layer, int
// input_size) {
//   char line[256];
//   char token[32];

//   for (int i = 0; i < layer->size; i++) {
//     strcpy(line, "   w: ");
//     const struct NN_neuron_s* neuron = &layer->neurons[i];
//     int n = NN_first == layer->type ? input_size : layer->feed->size;
//     for (int j = 0; j < n; j++) {
//       sprintf(token, "%8.4lf", neuron->weights[j]);
//       strcat(line, token);
//     }
//     strcat(line, " | b: ");
//     sprintf(token, "%8.4lf\n", neuron->bias);
//     strcat(line, token);
//     printf("%s", line);
//   }
// }

// void print_neural_network(struct NN_neural_network_s* nn) {
//   printf("output layer:\n");
//   print_neural_layer(&nn->output_layer, nn->info.input_size);
//   for (int i = nn->info.hidden_layers_size - 1; i >= 0; i--) {
//     printf("hidden layer %d (size %d):\n", i, nn->hidden_layers[i].size);
//     print_neural_layer(&nn->hidden_layers[i], nn->info.input_size);
//   }
// }

double func(double x) { return cos(4.0f * x * 3.14159265358979323846); }

void testNN() {
#undef EPOCHS
#define EPOCHS 100000

  struct NN_neural_network_s* nn = malloc(sizeof(struct NN_neural_network_s));
  struct NN_neural_workzone_s* nz = malloc(sizeof(struct NN_neural_workzone_s));

  NN_info_t info;
  info.learning_rate = 0.03;
  info.l2_decay = 0.00;
  info.activation = NN_relu;
  info.hidden_layers_size = 2;
  info.input_size = 1;
  info.output_size = 1;
  for (int i = 0; i < info.hidden_layers_size; i++) info.neurons_per[i] = 25;

  NN_init_neural_network(nn, &info);
  NN_init_neural_network_workzone(nz, nn);

  //  printf("******************\n");
  //  print_neural_network(nn);
  //  printf("******************\n");

  for (int k = 0; k < EPOCHS; k++) {
    nz->input[0] = NN_random(2.0, -1.0);
    nz->target[0] = func(nz->input[0]);
    NN_train_neural_network(nn, nz);
  }

  //  printf("******************\n");
  //  print_neural_network(nn);
  //  printf("******************\n");

  nz->input[0] = 0.789;
  NN_forward_propagate(nn, nz);
  nz->target[0] = func(nz->input[0]);
  printf("input......: %lf\n", nz->input[0]);
  printf("target.....: %lf\n", nz->target[0]);
  printf("prediction.: %lf\n", nz->prediction[0]);
  printf("******************\n");

  double sum = 0.0f;
  for (int i = 0; i < 10; i++) {
    nz->input[0] = NN_random(2.0, -1.0);
    NN_forward_propagate(nn, nz);
    nz->target[0] = func(nz->input[0]);

    double diff = (nz->target[0] - nz->prediction[0]);
    sum += diff * diff;
    printf("%d) target v. prediction: %lf v. %lf\n", i, nz->target[0],
           nz->prediction[0]);
  }
  printf("MSE: %lf\n", sum / 10.0);

  free(nn);
  free(nz);
}

int main() {
  setbuf(stdout, NULL);
  printf("hello world!\n");
  testNN();
  printf("goodbye!\n");
  return 0;
}
