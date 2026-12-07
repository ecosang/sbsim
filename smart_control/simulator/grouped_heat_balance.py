"""Assemble finite-volume heat balances with optional grouped temperatures."""

# This assembler intentionally reuses the base simulators' thermal internals.
# pylint: disable=protected-access

from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral

import numpy as np
from scipy import ndimage
from scipy import sparse

from smart_control.simulator import building as building_lib
from smart_control.simulator import building_radiation_utils
from smart_control.simulator import building_utils
from smart_control.simulator import cached_lu_simulator
from smart_control.simulator import constants

_REFERENCE_K = 295.65
_SLOPE = 4.0 * _REFERENCE_K**3


@dataclass(frozen=True)
class InteriorMass:
  """Effective thermal properties per square metre of floor."""

  capacity_per_m2: float = 30_000.0
  air_conductance_per_m2: float = 3.0
  exposed_area_per_m2: float = 1.0
  emissivity: float = 0.9

  def __post_init__(self):
    if not np.isfinite((
        self.capacity_per_m2,
        self.air_conductance_per_m2,
        self.exposed_area_per_m2,
        self.emissivity,
    )).all():
      raise ValueError('Interior mass properties must be finite')
    if self.capacity_per_m2 <= 0 or self.air_conductance_per_m2 < 0:
      raise ValueError(
          'Mass capacity must be positive and conductance nonnegative'
      )
    if self.exposed_area_per_m2 < 0 or not 0 <= self.emissivity <= 1:
      raise ValueError(
          'Exposed area must be nonnegative and emissivity in [0, 1]'
      )


@dataclass(frozen=True)
class HeatBalance:
  """Temperature mappings and SI coefficients of one implicit heat balance."""

  active: np.ndarray
  groups: np.ndarray
  storage: np.ndarray
  conduction: sparse.csr_matrix
  radiation: sparse.csr_matrix
  ambient: np.ndarray
  geometry: building_radiation_utils.ExteriorRadiationGeometry | None
  mass_active: np.ndarray
  mass_nodes: np.ndarray
  cv_storage: np.ndarray
  mass_cell_storage: np.ndarray
  radiation_diagonal: np.ndarray
  room_factors: sparse.csr_matrix
  radiation_local: sparse.csr_matrix | None = None


def _validate_block_size(block_cells):
  if block_cells is not None and (
      isinstance(block_cells, bool)
      or not isinstance(block_cells, Integral)
      or block_cells < 1
  ):
    raise ValueError('air block size must be a positive integer')


def _tile_cells(cells, block_cells):
  if block_cells is None:
    return (cells,)
  tiles = (cells - cells.min(axis=0)) // block_cells
  _, tile_index = np.unique(tiles, axis=0, return_inverse=True)
  order = np.argsort(tile_index, kind='stable')
  edges = np.cumsum(np.bincount(tile_index))[:-1]
  return np.split(cells[order], edges)


def _label_cells(cells):
  """Label four-connected components of a nonempty cell list."""
  local = cells - cells.min(axis=0)
  mask = np.zeros(tuple(local.max(axis=0) + 1), dtype=bool)
  mask[tuple(local.T)] = True
  labels, count = ndimage.label(mask)
  return labels[tuple(local.T)], count


def group_cells(solved, air, rooms, *, block_cells=None):
  """Return one group ID per active CV, merging only connected room air."""
  _validate_block_size(block_cells)
  active = np.zeros(air.shape, dtype=bool)
  active.ravel()[solved] = True
  active_air = active & air
  groups = np.full(air.shape, -1, dtype=np.int64)
  next_group = 0
  for cells in rooms:
    cells = cells[active_air[tuple(cells.T)]]
    if cells.size == 0:
      continue
    for tile in _tile_cells(cells, block_cells):
      labels, count = _label_cells(tile)
      groups[tuple(tile.T)] = next_group + labels - 1
      next_group += count
  positions = groups.ravel()[solved]
  individual = positions < 0
  positions[individual] = next_group + np.arange(np.count_nonzero(individual))
  return positions


def projection(positions):
  """Expand one temperature per group back into the active fine cells."""
  return sparse.csr_matrix(
      (np.ones(len(positions)), (np.arange(len(positions)), positions)),
      shape=(len(positions), int(positions.max()) + 1),
  )


def group_envelope_cells(
    solved, floor_plan, rooms, groups, *, wall_depth_cells=1
):
  """Join straight wall runs while retaining each layer across wall depth."""
  pos = np.full(floor_plan.shape, -1, dtype=int)
  pos.ravel()[solved] = np.arange(len(solved))
  contacts = np.full(floor_plan.shape, -1, dtype=int)
  contacts[floor_plan == constants.EXTERIOR_SPACE_VALUE_IN_FILE_INPUT] = -2
  for index, cells in enumerate(rooms):
    air = (
        floor_plan[tuple(cells.T)]
        == constants.INTERIOR_SPACE_VALUE_IN_FILE_INPUT
    )
    contacts[tuple(cells[air].T)] = index
  solid = np.isin(
      floor_plan,
      (
          constants.INTERIOR_WALL_VALUE_IN_FILE_INPUT,
          constants.FENESTRATION_VALUE_IN_FILE_INPUT,
      ),
  )
  directions = building_radiation_utils.FOUR_CONNECTED_DIRECTIONS
  faces = defaultdict(list)
  height, width = floor_plan.shape
  for row, col in np.argwhere(solid & (pos >= 0)):
    material = floor_plan[row, col]
    signature = []
    for side, (dr, dc) in enumerate(directions):
      for distance in range(1, wall_depth_cells + 1):
        r, c = row + dr * distance, col + dc * distance
        if not (0 <= r < height and 0 <= c < width):
          break
        if contacts[r, c] != -1:
          signature.append((side, contacts[r, c], distance))
          break
        if floor_plan[r, c] != material:
          break
    if len(signature) == 2 and signature[0][0] // 2 == signature[1][0] // 2:
      faces[(material, tuple(signature))].append((row, col))
  result = groups.copy()
  for cells in faces.values():
    coords = np.asarray(cells)
    labels, count = _label_cells(coords)
    positions = pos[tuple(coords.T)]
    for label in range(1, count + 1):
      members = positions[labels == label]
      result[members] = result[members[0]]
  return np.unique(result, return_inverse=True)[1]


def _room_enclosures(building, air):
  """Find connected physical air regions within each logical HVAC zone."""
  rooms = []
  for name, indices in building._room_dict.items():
    if not name.startswith(constants.ROOM_STRING_DESIGNATOR):
      continue
    cells = np.asarray(indices)
    cells = cells[air[tuple(cells.T)]]
    if cells.size:
      labels, count = _label_cells(cells)
      if count == 1:
        rooms.append(cells)
      else:
        rooms.extend(cells[labels == label] for label in range(1, count + 1))
  return rooms


def _exterior_geometry(
    sim,
    floor,
    active,
    group_at,
    size,
    solar_mass_at,
    convection_coefficient,
):
  """Project surface-eliminated facade absorption, emission, transmission."""
  building = sim.building
  glass = floor == constants.FENESTRATION_VALUE_IN_FILE_INPUT
  if glass.any() and not building.include_exterior_radiative_heat_transfer:
    raise ValueError(
        'Enable exterior geometry on the building when using glazing'
    )
  opaque = floor == constants.INTERIOR_WALL_VALUE_IN_FILE_INPUT
  wall = getattr(building, 'exterior_wall_radiative_properties', None)
  if wall is None:
    wall = building_lib.DefaultExteriorWallRadiationProperties()
  glazing = getattr(building, 'fenestration_radiative_properties', wall)
  areas = np.zeros((4, *floor.shape))
  absorbed_areas = np.zeros((4, *floor.shape))
  eff_emission = np.zeros(floor.shape)
  ambient_delta = np.zeros(floor.shape)
  active_mask = np.zeros(floor.shape, dtype=bool)
  active_mask.ravel()[active] = True
  height = building.floor_height_cm / 100
  sigma = constants.STEFAN_BOLTZMANN_CONSTANT
  epsilon = np.where(glass, glazing.epsilon, wall.epsilon)
  alpha = np.where(glass, glazing.alpha, wall.alpha)
  for r, c in np.argwhere(active_mask & (glass | opaque)):
    neighbors = building.neighbors[r][c]
    if len(neighbors) == 4:
      continue
    u, v = sim._get_cv_dimensions((r, c))
    k_cv = float(building.conductivity[r, c])
    eps_cv = float(epsilon[r, c])
    alpha_cv = float(alpha[r, c])
    for side, (dr, dc) in enumerate(
        building_radiation_utils.FOUR_CONNECTED_DIRECTIONS
    ):
      if (r + dr, c + dc) not in neighbors:
        face_area = height * (u if dr else v)
        length = v if dr else u
        gw = face_area / (length / (2.0 * k_cv))
        gc = convection_coefficient * face_area
        e_face = sigma * eps_cv * face_area
        phi = gw / (gw + gc + _SLOPE * e_face)
        areas[side, r, c] = face_area
        absorbed_areas[side, r, c] = phi * alpha_cv * face_area
        eff_emission[r, c] += phi * e_face
        ambient_delta[r, c] += phi * gc - (gw * gc / (gw + gc))
  exposed = areas.sum(axis=0)
  if glass.any() and glazing.tau > 0.0:
    air = active_mask & (floor == constants.INTERIOR_SPACE_VALUE_IN_FILE_INPUT)
    windows = building_radiation_utils.exterior_window_targets(
        floor, air, exposed > 0
    )
  else:
    windows = ()
  if solar_mass_at is None:
    solar_targets = group_at.ravel()
  else:
    solar_targets = np.where(
        solar_mass_at >= 0, solar_mass_at, group_at
    ).ravel()
  groups = group_at.ravel()[active]
  projected_areas = []
  for raw_area, abs_area in zip(areas, absorbed_areas):
    projected = np.bincount(
        groups, weights=abs_area.ravel()[active], minlength=size
    )
    for window, recipients in windows:
      np.add.at(
          projected,
          solar_targets[recipients],
          glazing.tau * raw_area.flat[window].sum() / recipients.size,
      )
    projected_areas.append(projected)
  emission = np.bincount(
      groups, weights=eff_emission.ravel()[active], minlength=size
  )
  ambient_delta_group = np.bincount(
      groups, weights=ambient_delta.ravel()[active], minlength=size
  )
  orientation = getattr(building, 'floor_plan_orientation', 0.0)
  if not 0 <= orientation <= 360:
    raise ValueError('Floor plan orientation must be between 0 and 360')
  return (
      building_radiation_utils.ExteriorRadiationGeometry(
          face_areas=np.stack(projected_areas),
          azimuths=tuple(
              (direction + orientation) % 360
              for direction in building_radiation_utils.EXTERIOR_FACE_AZIMUTHS
          ),
          absorptivity=np.ones(size),
          emission=emission,
          transmittance=0.0,
          window_targets=(),
          mass_mask=np.zeros(size, dtype=bool),
      ),
      ambient_delta_group,
  )


def _mass_properties(sim, floor, active, native, config):
  """Return fine air indices, mass capacity, coupling and exposed gray area."""
  building = sim.building
  mass_positions = np.flatnonzero(
      floor.ravel()[active] == constants.INTERIOR_SPACE_VALUE_IN_FILE_INPUT
  )
  mass_active = active[mass_positions]
  cells = np.unravel_index(mass_active, floor.shape)
  area = np.array(
      [np.prod(sim._get_cv_dimensions((r, c))) for r, c in zip(*cells)],
      dtype=float,
  )
  if config is None and building.include_interior_mass:
    height = building.floor_height_cm / 100
    storage = (
        building.interior_mass_density[cells]
        * building.interior_mass_heat_capacity[cells]
        * area
        * height
        / sim._time_step_sec
    )
    conductance = native['mass_conductance'][mass_positions]
    epsilon = getattr(building, '_epsilon_interior_mass', None)
    if epsilon is None:
      epsilon = InteriorMass().emissivity
    else:
      epsilon = epsilon[cells]
    gray_area = epsilon * area
  else:
    if config is None:
      config = InteriorMass()
    storage = config.capacity_per_m2 * area / sim._time_step_sec
    conductance = config.air_conductance_per_m2 * area
    gray_area = (config.emissivity * config.exposed_area_per_m2) * area
  if np.any(~np.isfinite(storage)) or np.any(storage <= 0):
    raise ValueError('Interior mass cells require positive finite capacity')
  if np.any(~np.isfinite(conductance)) or np.any(conductance < 0):
    raise ValueError(
        'Interior mass cells require nonnegative finite conductance'
    )
  return mass_positions, mass_active, storage, conductance, gray_area


def _wall_emissivity(building, floor, solid):
  native = getattr(building, '_epsilon', None)
  if native is not None and native.shape == floor.shape:
    return native
  wall = getattr(building, 'exterior_wall_radiative_properties', None)
  if wall is None:
    wall = building_lib.DefaultExteriorWallRadiationProperties()
  glazing = getattr(building, 'fenestration_radiative_properties', wall)
  inside = building_lib.DefaultInsideWallRadiationProperties()
  outdoor = floor == constants.EXTERIOR_SPACE_VALUE_IN_FILE_INPUT
  exposed = ndimage.binary_dilation(outdoor) & solid
  glass = floor == constants.FENESTRATION_VALUE_IN_FILE_INPUT
  return np.where(
      glass, glazing.epsilon, np.where(exposed, wall.epsilon, inside.epsilon)
  )


def _interior_radiation(
    sim, building, floor, rooms, group_at, mass_at, mass_area_at, size
):
  """Build surface-eliminated local radiation + rank-one room factors.

  Eliminating the massless interior wall surface temperature T_s on each
  wall-air face via Woodbury yields:
    R_int = L_int - F_eff^T F_eff
  where L_int only couples each wall node to its adjacent air node (zero extra
  fill-in) and F_eff remains strictly rank-one per room enclosure.
  """
  solid = np.isin(
      floor,
      (
          constants.INTERIOR_WALL_VALUE_IN_FILE_INPUT,
          constants.FENESTRATION_VALUE_IN_FILE_INPUT,
      ),
  )
  emissivity = _wall_emissivity(building, floor, solid)
  height = building.floor_height_cm / 100.0
  sigma = constants.STEFAN_BOLTZMANN_CONSTANT
  local_rows, local_cols, local_vals = [], [], []
  factor_rows, factor_cols, factor_vals = [], [], []
  for room_index, cells in enumerate(rooms):
    room_weights: dict[int, float] = defaultdict(float)
    total_weight = 0.0
    for r, c in cells:
      a_grp = int(group_at[r, c])
      if a_grp < 0:
        continue
      u_a, v_a = sim._get_cv_dimensions((int(r), int(c)))
      k_a = float(building.conductivity[r, c])
      for nr, nc in building.neighbors[r][c]:
        if not solid[nr, nc] or group_at[nr, nc] < 0:
          continue
        w_grp = int(group_at[nr, nc])
        u_w, v_w = sim._get_cv_dimensions((int(nr), int(nc)))
        horizontal = nc != c
        l_w = u_w if horizontal else v_w
        l_a = u_a if horizontal else v_a
        face_area = (min(v_w, v_a) if horizontal else min(u_w, u_a)) * height
        k_w = float(building.conductivity[nr, nc])
        g_w = 2.0 * k_w * face_area / l_w
        g_a = 2.0 * k_a * face_area / l_a
        g_surf = g_w + g_a
        beta = g_w / g_surf
        alpha = g_a / g_surf
        w_hat = sigma * float(emissivity[nr, nc]) * face_area
        if w_hat <= 0.0:
          continue
        w_tilde = w_hat * g_surf / (g_surf + _SLOPE * w_hat)
        local_rows.extend((w_grp, a_grp, w_grp, a_grp))
        local_cols.extend((w_grp, a_grp, a_grp, w_grp))
        local_vals.extend((
            w_tilde * beta * beta,
            w_tilde * alpha * alpha,
            w_tilde * beta * alpha,
            w_tilde * beta * alpha,
        ))
        room_weights[w_grp] += w_tilde * beta
        room_weights[a_grp] += w_tilde * alpha
        total_weight += w_tilde

    room = tuple(cells.T)
    room_mass = mass_at[room] >= 0
    if np.any(room_mass):
      m_nodes = mass_at[room][room_mass]
      m_weights = sigma * mass_area_at[room][room_mass]
      for m_node, w_m in zip(m_nodes, m_weights):
        if w_m <= 0.0:
          continue
        m_int = int(m_node)
        local_rows.append(m_int)
        local_cols.append(m_int)
        local_vals.append(float(w_m))
        room_weights[m_int] += float(w_m)
        total_weight += float(w_m)

    if total_weight <= 0.0:
      continue
    inv_sqrt = 1.0 / np.sqrt(total_weight)
    for node, weight in sorted(room_weights.items()):
      factor_rows.append(room_index)
      factor_cols.append(node)
      factor_vals.append(weight * inv_sqrt)

  local_rad = sparse.csr_matrix(
      (local_vals, (local_rows, local_cols)), shape=(size, size)
  )
  local_rad.sum_duplicates()
  factors = sparse.csr_matrix(
      (factor_vals, (factor_rows, factor_cols)), shape=(len(rooms), size)
  )
  return local_rad, factors


def assemble(
    sim,
    convection_coefficient,
    *,
    grouped,
    wall_depth_cells,
    air_block_cells,
    include_interior_radiative_heat_transfer,
    include_exterior_radiative_heat_transfer,
    include_interior_mass,
    interior_mass,
    solar_to_interior_mass=True,
):
  """Assemble the same conductance and gray area-ratio radiation on either grid.

  Effective mass properties are per floor area. Without an explicit
  configuration, native mass uses the building's volumetric capacity and
  exchange coefficient, plus its emissivity when available and unit exposed
  area per floor area.
  Glazing transmits shortwave power to interior mass nodes when interior mass
  is enabled (by default), otherwise to the connected air groups.
  """
  building = sim.building
  floor = building_utils.guarantee_air_padding_in_frame(building.floor_plan)
  if floor.shape != building.temp.shape:
    raise ValueError('Floor plan and temperature grid have different shapes')
  if (
      building.include_interior_mass
      and building.interior_mass_mask.shape != floor.shape
  ):
    raise ValueError(
        'The native interior mass grid must match the padded floor plan'
    )
  native = cached_lu_simulator.CachedLUSimulator._build_static(
      sim, convection_coefficient
  )
  active = native['solved']
  if not active.size:
    raise ValueError('Floor plan has no active control volumes')
  air = floor == constants.INTERIOR_SPACE_VALUE_IN_FILE_INPUT
  rooms = _room_enclosures(building, air)
  if grouped:
    groups = group_cells(active, air, rooms, block_cells=air_block_cells)
    groups = group_envelope_cells(
        active, floor, rooms, groups, wall_depth_cells=wall_depth_cells
    )
    mapping = projection(groups)
  else:
    groups = np.arange(len(active))
    mapping = None
  cv_storage = native['storage']
  core = native['a_cond']
  if building.include_interior_mass:
    core = core - sparse.diags(native['mass_conductance'])
  if mapping is not None:
    core = (mapping.T @ core @ mapping).tocsr()
  node_count = core.shape[0]
  storage = np.bincount(groups, weights=cv_storage, minlength=node_count)
  ambient = np.bincount(
      groups, weights=native['boundary_conductance'], minlength=node_count
  )
  group_at = np.full(floor.shape, -1, dtype=int)
  group_at.ravel()[active] = groups
  mass_at = np.full(floor.shape, -1, dtype=int)
  mass_area_at = np.zeros(floor.shape)
  mass_active = np.empty(0, dtype=int)
  mass_nodes = np.empty(0, dtype=int)
  mass_cell_storage = np.empty(0)

  if include_interior_mass:
    mass_positions, mass_active, mass_cell_storage, conductance, gray_area = (
        _mass_properties(sim, floor, active, native, interior_mass)
    )
    mass_air = groups[mass_positions]
    _, mass_group = np.unique(mass_air, return_inverse=True)
    mass_count = np.max(mass_group, initial=-1) + 1
    mass_nodes = node_count + mass_group
    mass_at.ravel()[mass_active] = mass_nodes
    mass_area_at.ravel()[mass_active] = gray_area
    mass_storage = np.bincount(
        mass_group, weights=mass_cell_storage, minlength=mass_count
    )
    if mass_count:
      links = sparse.csr_matrix(
          (-conductance, (mass_air, mass_group)), shape=(node_count, mass_count)
      )
      air_exchange = np.bincount(
          mass_air, weights=conductance, minlength=node_count
      )
      mass_exchange = np.bincount(
          mass_group, weights=conductance, minlength=mass_count
      )
      core = sparse.bmat(
          (
              (core + sparse.diags(air_exchange), links),
              (links.T, sparse.diags(mass_storage + mass_exchange)),
          ),
          format='csr',
      )
    storage = np.concatenate((storage, mass_storage))
    ambient = np.pad(ambient, (0, mass_count))

  size = storage.size
  if include_interior_radiative_heat_transfer:
    radiation_local, room_factors = _interior_radiation(
        sim, building, floor, rooms, group_at, mass_at, mass_area_at, size
    )
  else:
    radiation_local = sparse.csr_matrix((size, size))
    room_factors = sparse.csr_matrix((0, size))
  geometry = None
  if include_exterior_radiative_heat_transfer:
    solar_mass_at = (
        mass_at if include_interior_mass and solar_to_interior_mass else None
    )
    geometry, ambient_delta = _exterior_geometry(
        sim,
        floor,
        active,
        group_at,
        size,
        solar_mass_at,
        convection_coefficient,
    )
    core = (core + sparse.diags(ambient_delta)).tocsr()
    ambient = ambient + ambient_delta
    radiation_local = (
        radiation_local + sparse.diags(geometry.emission)
    ).tocsr()
  radiation_local.eliminate_zeros()
  radiation = (radiation_local - room_factors.T @ room_factors).tocsr()
  radiation.eliminate_zeros()
  return HeatBalance(
      active,
      groups,
      storage,
      core.tocsr(),
      radiation,
      ambient,
      geometry,
      mass_active,
      mass_nodes,
      cv_storage,
      mass_cell_storage,
      radiation_local.diagonal().copy(),
      room_factors,
      radiation_local,
  )
