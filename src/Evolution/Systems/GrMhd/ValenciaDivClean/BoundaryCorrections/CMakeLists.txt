#
# Distributed under the MIT License.
# See LICENSE.txt for details.

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  FaceFrame.cpp
  FaceRoutine.cpp
  Hll.cpp
  Hlld.cpp
  HlldKernel.cpp
  Hllx.cpp
  HllxKernel.cpp
  Rusanov.cpp
  SpecialRelativisticMhd.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  FaceFrame.hpp
  FaceRoutine.hpp
  Factory.hpp
  Hll.hpp
  Hlld.hpp
  HlldKernel.hpp
  Hllx.hpp
  HllxKernel.hpp
  NamespaceDocs.hpp
  Rusanov.hpp
  SpecialRelativisticMhd.hpp
  )
