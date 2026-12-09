#include "app.hpp"
#include "util.hpp"
#include <cstdio>

int main(int argc, char** argv) {
  streml::port::binary_stdio();
  streml::par::init(&argc, &argv);
  int rc = 1;
  try {
    rc = streml::run_app(argc, argv);
  } catch (const std::exception& e) {
    if (streml::LOG.is_root) {
      fprintf(stderr, "\nError: %s\n", e.what());
      if (streml::LOG.fp) { fprintf(streml::LOG.fp, "\nError: %s\n", e.what()); fflush(streml::LOG.fp); }
    }
    if (streml::par::size() > 1) streml::par::abort_all();
    rc = 1;
  }
  streml::par::finalize();
  return rc;
}
