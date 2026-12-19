#include "gui.h"

struct Game {
  struct Player {
    enum Action {
      Run = 0,
      Duck,
      Jump,
      Leap,
      Swim,
      Scale,
    };
    Ivec2 p;
  };
  struct Tile {
    GUI& gui;
    enum Type { Ground = 0, Tree, Bush, Swamp, Lake, Rock };
    static const char* typeName(Type t) {
      switch (t) {
        case Ground:
          return "GRND";
        case Tree:
          return "TREE";
        case Bush:
          return "BUSH";
        case Swamp:
          return "SWMP";
        case Lake:
          return "LAKE";
        case Rock:
          return "ROCK";
      }
      return "xxxx";
    }

    static const char* typeSource(Type t) {
      switch (t) {
        case Ground:
          return "assets/ground.bmp";
        case Tree:
          return "assets/tree.bmp";
        case Bush:
          return "assets/bush.bmp";
        case Swamp:
          return "assets/swamp.bmp";
        case Lake:
          return "assets/lake.bmp";
        case Rock:
          return "assets/rock.bmp";
      }
      return "";
    }
    Type type;
    std::string name;
    Player::Action action;
    int w;
    GUI::Image sprite;
    Tile(GUI& gui, Type type)
        : gui(gui),
          type(type),
          name(typeName(type)),
          action(static_cast<Player::Action>(type)) {
      gui.loadImage(typeName(type), typeSource(type));
      gui.imageData(typeName(type), sprite);
      w = sprite.w;
    }
    void draw(GUI::Image& map, int x) {
      if (map.h == sprite.h) {
        if ((x + sprite.w) <= map.w) {
          // Draw the sprite at the given x position
          for (int sy = 0; sy < sprite.h; sy++) {
            for (int sx = 0; sx < sprite.w; sx++) {
              auto pix = sprite.get(sx, sy);
              if (pix.r == 255 && pix.g == 0 && pix.b == 255) continue;
              map.get(x + sx, sy) = pix;
            }
          }
        }
      }
    };
  };

  GUI& gui;
  GUI::Image bg;
  std::vector<int> map;
  int mapSize = 0;
  std::vector<Tile> tiles;
  GUI::Image img;

  Game(GUI& gui) : gui(gui) {
    tiles.emplace_back(gui, Tile::Ground);
    tiles.emplace_back(gui, Tile::Tree);
    tiles.emplace_back(gui, Tile::Bush);
    tiles.emplace_back(gui, Tile::Swamp);
    tiles.emplace_back(gui, Tile::Lake);
    tiles.emplace_back(gui, Tile::Rock);
    gui.loadImage("sky", "assets/sky.bmp");
    gui.imageData("sky", bg);
  }

  bool loadMapFromBMP(std::string_view filename) {
    gui.loadImage("map", filename);
    GUI::Image img;
    gui.imageData("map", img);
    if (!img.isLoaded()) {
      return false;
    }
    int x = 0;

    auto is_sprite = [&](int x, const GUI::Image& sprite) {
      if (x + sprite.w > img.w) return false;
      for (int sy = 0; sy < sprite.h; sy++) {
        for (int sx = 0; sx < sprite.w; sx++) {
          auto pix1 = img.get(x + sx, sy);
          auto pix2 = sprite.get(sx, sy);
          if (pix1.r != pix2.r || pix1.g != pix2.g || pix1.b != pix2.b) {
            return false;
          }
        }
      }
      return true;
    };

    while (x < img.w) {
      bool found = false;
      for (int i = 0; i < (int)tiles.size(); i++) {
        auto& tile = tiles[i];
        if (is_sprite(x, tile.sprite)) {
          map.push_back(i);
          found = true;
          x += tile.w;
          break;
        }
      }
      if (!found) {
        printf("Error! sprite not found @ x = %d for map '%s'\n", x,
               filename.data());
        map.clear();
        return false;
      }
    }
    mapSize = 0;
    for (auto i : map) {
      mapSize += tiles[i].w;
    }
    printf("Map initalized, size: %d\n", mapSize);
    printf("[ ");
    for (auto i : map) {
      printf("%s ", tiles[i].name.c_str());
    }
    printf("]\n");
    return true;
  }

  void draw() {
    img.w = mapSize;
    img.h = tiles[0].sprite.h;
    img.data.resize(img.w * img.h);
    for (int y = 0; y < img.h; y++) {
      auto pix = bg.get(0, y);
      for (int x = 0; x < img.w; x++) {
        img.get(x, y) = pix;
      }
    }
    int x = 0;
    for (auto i : map) {
      auto& tile = tiles[i];
      tile.draw(img, x);
      x += tile.w;
    }
  }
};

struct Quinn : public GUI {
  Quinn(int w = 1000, int h = 100, Uint32 dtMs = 20, float pixelsPerUnit = 1.0f)
      : GUI(w, h, dtMs, pixelsPerUnit) {}

  std::unique_ptr<Game> g;
  void init() override {
    printf("***** INIT *****\n");
    loadFont("lemonmilk", "assets/LemonMilk.otf", 18);
    g = std::make_unique<Game>(*this);
    g->loadMapFromBMP("assets/map.bmp");
    // g->draw();
    // saveMapAsPPM("map.ppm");
    printf("****************\n");
  }

  void drawBg() {
    g->draw();
    for (int y = 0; y < h; y++) {
      for (int x = 0; x < w; x++) {
        float fx = static_cast<float>(x) / w;
        float fy = static_cast<float>(y) / h;
        plot(x, y, g->img.sample(Vec2(fx, fy)));
      }
    }
  }

  void draw() override {
    // clear(torgb("#17122e"));
    drawBg();
  }

  void saveMapAsPPM(const std::string& filename) {
    FILE* fp = fopen(filename.c_str(), "wb");
    if (!fp) {
      printf("Error opening file for writing: %s\n", filename.c_str());
      return;
    }
    fprintf(fp, "P6\n%d %d\n255\n", g->img.w, g->img.h);
    for (int y = 0; y < g->img.h; y++) {
      for (int x = 0; x < g->img.w; x++) {
        auto c = g->img.get(x, y);
        unsigned char r = static_cast<unsigned char>(c.r * 255);
        unsigned char g = static_cast<unsigned char>(c.g * 255);
        unsigned char b = static_cast<unsigned char>(c.b * 255);
        fwrite(&b, 1, 1, fp);
        fwrite(&g, 1, 1, fp);
        fwrite(&r, 1, 1, fp);
      }
    }
    fclose(fp);
  }

  void drawLate() override {
    // text("lemonmilk", "www.youtube.com/faisal_who", Vec2(-300.0f, -160.0f),
    //      torgb("#f0e5e5"));
    // // text("lemonmilk", "github.com/frabbani", Vec2(-25.0f, 350.0f),
    // //      torgb("#f0e5e5"));
  }
};

int main() {
  Quinn q;
  return q.run();
  return 0;
}