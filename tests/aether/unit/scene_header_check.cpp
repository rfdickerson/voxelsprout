// This translation unit receives only scene's include root, no format/core paths.
#include <aether/scene/image.hpp>
static_assert(sizeof(aether::scene::ImageMip::width) == 4);
aether::scene::Image neutral_image() { return {aether::scene::ImageEncoding::rgba8, aether::scene::ColorSpace::linear, {}, {}}; }

#include <aether/scene/mesh.hpp>
aether::scene::Mesh neutral_mesh() { return {}; }
