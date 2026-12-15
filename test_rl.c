#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "reinforce.h"

#define STEPS 10000
#define REPORT_INTERVAL 1000

struct env_s {
  int state;
  int correct;
  double reward;
};

enum tile_type_e { empty, rock, tree, water, grass };
const char* tile_type_to_string(enum tile_type_e type) {
  switch (type) {
    case rock:
      return "ROCK";
    case tree:
      return "TREE";
    case water:
      return "WATR";
    case grass:
      return "GRAS";
    case empty:
    default:
      return "----";
  }
}

struct tile_s {
  enum tile_type_e type;
};

enum tile_type_e tile_type_from_rgb(unsigned char r, unsigned char g,
                                    unsigned char b) {
  unsigned char tree_rgb[3] = {0, 128, 0};
  unsigned char rock_rgb[3] = {192, 192, 192};
  unsigned char grass_rgb[3] = {0, 255, 0};
  unsigned char water_rgb[3] = {0, 128, 255};

  if (r == tree_rgb[0] && g == tree_rgb[1] && b == tree_rgb[2]) return tree;
  if (r == rock_rgb[0] && g == rock_rgb[1] && b == rock_rgb[2]) return rock;
  if (r == grass_rgb[0] && g == grass_rgb[1] && b == grass_rgb[2]) return grass;
  if (r == water_rgb[0] && g == water_rgb[1] && b == water_rgb[2]) return water;
  return empty;
}

struct map_s {
  int w, h;
  struct tile_s* tiles;
  // ground is 1 pixel
  // entrance @ {0,1}
  // exit @ (w-1, 1)
  // character is 2 pixels tall
};

#pragma pack(push, 1)
struct bmp_header_s {
  unsigned char signature[2];
  unsigned int file_size;
  unsigned int reserved;
  unsigned int data_offset;
  unsigned int header_size;
  unsigned int width;
  unsigned int height;
  unsigned short planes;
  unsigned short bits_per_pixel;
};
#pragma pack(pop)

void load_map(struct map_s* map, const char* filename) {
  unsigned char tree_rgb[3] = {0, 128, 0};
  unsigned char rock_rgb[3] = {192, 192, 192};
  unsigned char grass_rgb[3] = {0, 255, 0};
  unsigned char water_rgb[3] = {0, 128, 255};

  FILE* fp = fopen(filename, "rb");
  if (!fp) {
    perror("Failed to open BMP file");
    return;
  }
  fseek(fp, 0, SEEK_END);
  long filesize = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  unsigned char* bmp_data = malloc(filesize);
  if (!bmp_data) {
    perror("Failed to allocate memory for BMP data");
    fclose(fp);
    return;
  }
  fread(bmp_data, 1, filesize, fp);
  fclose(fp);

  struct bmp_header_s* bmp = (struct bmp_header_s*)bmp_data;
  if (bmp->signature[0] != 'B' || bmp->signature[1] != 'M' ||
      bmp->bits_per_pixel != 24 || bmp->width % 4 != 0) {
    fprintf(stderr, "Invalid BMP file\n");
    free(bmp_data);
    return;
  }
  unsigned char* pixel_data = bmp_data + bmp->data_offset;

  printf("BMP signature: %c%c\n", bmp->signature[0], bmp->signature[1]);
  printf("BMP width: %u, height: %u\n", bmp->width, bmp->height);
  printf("BMP header size: %u\n", bmp->header_size);
  printf("BMP data offset: %u\n", bmp->data_offset);
  printf("BMP bits per pixel: %u\n", bmp->bits_per_pixel);
  // BMP files store pixels bottom-to-top
  map->w = bmp->width;
  map->h = bmp->height;
  map->tiles = malloc(map->w * map->h * sizeof(struct tile_s));
  for (int y = 0; y < map->h; y++) {
    for (int x = 0; x < map->w; x++) {
      unsigned char* pixel = pixel_data + (y * bmp->width + x) * 3;
      map->tiles[y * map->w + x].type =
          tile_type_from_rgb(pixel[2], pixel[1], pixel[0]);
    }
  }

  free(bmp_data);
}

static void set_input(RL_agent_state_t agent, double* input) {
  struct env_s* env = agent;
  input[0] = env->state ? 1.0 : -1.0;
}

static void act(RL_agent_state_t agent, int action) {
  struct env_s* env = agent;
  // Each state rewards choosing the opposite action.
  int correct = action == 1 - env->state;
  env->reward = correct ? 1.0 : -1.0;
  env->correct += correct;
  env->state = 1 - env->state;
}

static double reward(RL_agent_state_t agent) {
  struct env_s* env = agent;
  return env->reward;
}

void map_test() {
  struct map_s map = {0};
  load_map(&map, "test_map.bmp");
  if (map.tiles) free(map.tiles);
  for (int y = map.h - 1; y >= 0; y--) {
    for (int x = 0; x < map.w; x++) {
      printf("%s ", tile_type_to_string(map.tiles[y * map.w + x].type));
    }
    printf("\n");
  }
}

int main(void) {
  map_test();
  // struct env_s env = {0};
  // NN_info_t info = {0};
  // info.activation = NN_tanh;
  // info.learning_rate = 0.01;
  // info.input_size = 1;
  // info.output_size = 2;
  // info.hidden_layers_size = 1;
  // info.neurons_per[0] = 8;

  // NN_seed_random(123);
  // RL_agent_t agent =
  //     RL_init(RL_qlearn, 0.1, 0.1, 0.5, &info, set_input, reward, act,
  //     &env);

  // int last_correct = 0;
  // for (int step = 1; step <= STEPS; step++) {
  //   RL_step(agent);
  //   if (step % REPORT_INTERVAL == 0) {
  //     last_correct = env.correct;
  //     printf("steps %5d-%5d: %d/%d correct\n", step - REPORT_INTERVAL + 1,
  //     step,
  //            last_correct, REPORT_INTERVAL);
  //     env.correct = 0;
  //   }
  // }

  // RL_term(&agent);
  // if (last_correct < 850) {
  //   fprintf(stderr, "Q-learning test failed\n");
  //   return 1;
  // }
  // puts("Q-learning test passed");
  return 0;
}
