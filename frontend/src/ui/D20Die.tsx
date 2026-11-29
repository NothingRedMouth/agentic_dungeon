import { useEffect, useRef } from 'react'
import * as CANNON from 'cannon-es'
import * as THREE from 'three'

type D20DieProps = {
  result: number | null
  rolling: boolean
  onResult: (result: number) => void
}

type Face = {
  normal: THREE.Vector3
  center: THREE.Vector3
  labelUp: THREE.Vector3
  number: number
}

type FaceVisual = {
  badge: THREE.MeshBasicMaterial
  label: THREE.MeshBasicMaterial
}

// -----------------------------------------------------------------------------
// D20 CONFIGURATION
// Все параметры, которые могут понадобиться для ручной настройки, собраны здесь.
// -----------------------------------------------------------------------------
export const D20_CONFIG = {
  geometry: {
    faceCount: 20,
    radius: 0.72,
  },
  camera: {
    fov: 38,
    near: 0.1,
    far: 100,
    position: { x: 0, y: 8.8, z: 0 },
    maxPixelRatio: 1.5,
  },
  table: {
    width: 5.5,
    depth: 3.25,
    floorY: -1.45,
    wallThickness: 0.18,
    wallHeight: 4.2,
  },
  physics: {
    gravity: 7.0,
    fixedStep: 1 / 120,
    maxFrameDelta: 0.05,
    maxSubstepsPerFrame: 8,
    solverIterations: 12,
    solverTolerance: 0.001,
    mass: 1,
    linearDamping: 0.08,
    angularDamping: 0.14,
    allowSleep: true,
    sleepTimeLimit: 0.3,
    sleepSpeedLimit: 0.16,
    friction: 0.36,
    restitution: 0.4,
  },
  throw: {
    startPosition: { x: -1.45, y: 1.35, z: -0.72 },
    velocityX: { min: 2.65, max: 3.35 },
    velocityY: { min: 1.35, max: 1.9 },
    velocityZ: { min: 1.45, max: 2.25 },
    // Initial spin was reduced: the die still tumbles, but does not look frantic.
    angularVelocityX: { min: 7, max: 10 },
    angularVelocityY: { min: 8, max: 11 },
    angularVelocityZ: { min: 6.5, max: 9.5 },
  },
  bias: {
    // Bias is active from the first physics step. The smooth ramp keeps its
    // first few seconds almost imperceptible instead of introducing a delay.
    rampMs: 1_000,
    ballastMultiplier: 1.50,
    landingStartMs: 1_500,
    landingRampMs: 1_000,
    landingBallastMultiplier: 0.5,
    recoveryStartMs: 6_000,
    recoveryRampMs: 3_000,
    recoveryBallastMultiplier: 0.35,
    alignmentStrength: 0.45,
    landingAlignmentStrength: 0.85,
    recoveryAlignmentStrength: 1.3,
    maxAlignmentTorque: 5.2,
    baseAngularDamping: 0.04,
    landingAngularDamping: 0.35,
    recoveryAngularDamping: 0.2,
    deadlockEpsilon: 1e-6,
  },
  walls: {
    releaseMinMs: 1_000,
    releaseLinearSpeedSq: 1.45,
    releaseAngularSpeedSq: 5,
    releaseHoldMs: 150,
  },
  recovery: {
    hardTimeoutMs: 22_000,
  },
  stability: {
    targetFaceDot: 0.975,
    linearSpeedSq: 0.045,
    angularSpeedSq: 0.12,
    stableMs: 180,
  },
  reveal: {
    durationMs: 1_200,
    finalScale: 1.28,
    finalPosition: { x: 0, y: -0.25, z: 0 },
  },
  visual: {
    antialias: true,
    powerPreference: 'low-power',
    labelCanvasSize: 256,
    labelFont: '700 82px Inter, system-ui, sans-serif',
    labelTextColor: '#d9e6ff',
    labelUnderlineColor: 'rgba(217, 230, 255, 0.78)',
    labelTextX: 128,
    labelTextY: 126,
    underlineX: 108,
    underlineY: 184,
    underlineWidth: 40,
    underlineHeight: 4,
    labelTopTint: 0xffffff,
    labelBottomTint: 0x38465c,
    bottomTintStartDot: 0.1,
    badgeColor: 0x152338,
    badgeOpacity: 0.5,
    badgeRadius: 0.19,
    badgeSegments: 3,
    labelPlaneSize: 0.38,
    faceOffset: 0.028,
    labelOffset: 0.008,
    edgeColor: 0x9ab8e8,
    edgeOpacity: 0.9,
    revealEdgeOpacity: 0.5,
    alphaTest: 0.02,
    badgePolygonOffset: -2,
    labelPolygonOffset: -4,
  },
} as const

const UP = new THREE.Vector3(0, 1, 0)
const VIEW_UP = new THREE.Vector3(0, 0, -1)
const LOCAL_FORWARD = new THREE.Vector3(0, 0, 1)
const LOCAL_UP = new THREE.Vector3(0, 1, 0)
const TOP_LABEL_TINT = new THREE.Color(D20_CONFIG.visual.labelTopTint)
const BOTTOM_LABEL_TINT = new THREE.Color(D20_CONFIG.visual.labelBottomTint)
const FINAL_POSITION = new THREE.Vector3(
  D20_CONFIG.reveal.finalPosition.x,
  D20_CONFIG.reveal.finalPosition.y,
  D20_CONFIG.reveal.finalPosition.z,
)

const clamp01 = (value: number) => THREE.MathUtils.clamp(value, 0, 1)

const smoothStep = (value: number) => {
  const t = clamp01(value)
  return t * t * (3 - 2 * t)
}

const randomBetween = (min: number, max: number) => min + Math.random() * (max - min)

/** Shoemake's method: produces a uniformly distributed random unit quaternion. */
const randomUnitQuaternion = () => {
  const u1 = Math.random()
  const u2 = Math.random()
  const u3 = Math.random()

  return new THREE.Quaternion(
    Math.sqrt(1 - u1) * Math.sin(2 * Math.PI * u2),
    Math.sqrt(1 - u1) * Math.cos(2 * Math.PI * u2),
    Math.sqrt(u1) * Math.sin(2 * Math.PI * u3),
    Math.sqrt(u1) * Math.cos(2 * Math.PI * u3),
  ).normalize()
}

/**
 * Reads the 20 triangular faces from IcosahedronGeometry and assigns a d20
 * numbering scheme in which every pair of opposite faces sums to 21.
 */
const makeFaces = (geometry: THREE.BufferGeometry): Face[] => {
  const positions = geometry.getAttribute('position')

  if (!positions || positions.count !== D20_CONFIG.geometry.faceCount * 3) {
    throw new Error(
      `D20 geometry must contain ${D20_CONFIG.geometry.faceCount} non-indexed triangles; received ${positions?.count ?? 0} vertices.`,
    )
  }

  const faces: Omit<Face, 'number'>[] = []

  for (let index = 0; index < positions.count; index += 3) {
    const a = new THREE.Vector3().fromBufferAttribute(positions, index)
    const b = new THREE.Vector3().fromBufferAttribute(positions, index + 1)
    const c = new THREE.Vector3().fromBufferAttribute(positions, index + 2)

    const center = a.clone().add(b).add(c).multiplyScalar(1 / 3)
    const normal = b.clone().sub(a).cross(c.clone().sub(a)).normalize()

    // Keep every face normal directed outwards, regardless of vertex winding.
    if (normal.dot(center) < 0) normal.negate()

    const faceRotation = new THREE.Quaternion().setFromUnitVectors(LOCAL_FORWARD, normal)
    const labelUp = LOCAL_UP.clone().applyQuaternion(faceRotation).normalize()

    faces.push({ normal, center, labelUp })
  }

  const pairs: [number, number][] = []
  const used = new Set<number>()

  faces.forEach((face, index) => {
    if (used.has(index)) return

    let oppositeIndex = -1
    let lowestDot = Infinity

    faces.forEach((candidate, candidateIndex) => {
      if (candidateIndex === index || used.has(candidateIndex)) return

      const dot = face.normal.dot(candidate.normal)
      if (dot < lowestDot) {
        lowestDot = dot
        oppositeIndex = candidateIndex
      }
    })

    if (oppositeIndex < 0 || lowestDot > -0.999) {
      throw new Error(`Could not find an opposite face for D20 face ${index}.`)
    }

    used.add(index)
    used.add(oppositeIndex)
    pairs.push([index, oppositeIndex])
  })

  if (pairs.length !== D20_CONFIG.geometry.faceCount / 2) {
    throw new Error(`Expected 10 opposite face pairs, received ${pairs.length}.`)
  }

  // Stable ordering makes the face numbering deterministic between renders.
  pairs.sort(([left], [right]) => {
    const a = faces[left].normal
    const b = faces[right].normal

    return Math.atan2(a.z, a.x) - Math.atan2(b.z, b.x) || a.y - b.y
  })

  const numbers = new Array<number>(faces.length)

  pairs.forEach(([a, b], pairIndex) => {
    numbers[a] = pairIndex + 1
    numbers[b] = D20_CONFIG.geometry.faceCount - pairIndex
  })

  return faces.map((face, index) => ({ ...face, number: numbers[index] }))
}

const makeNumberCanvas = (number: number) => {
  const canvas = document.createElement('canvas')
  canvas.width = D20_CONFIG.visual.labelCanvasSize
  canvas.height = D20_CONFIG.visual.labelCanvasSize

  const context = canvas.getContext('2d')
  if (!context) return canvas

  context.clearRect(0, 0, canvas.width, canvas.height)
  context.fillStyle = D20_CONFIG.visual.labelTextColor
  context.font = D20_CONFIG.visual.labelFont
  context.textAlign = 'center'
  context.textBaseline = 'middle'
  context.fillText(String(number), D20_CONFIG.visual.labelTextX, D20_CONFIG.visual.labelTextY)

  // The underline makes 6/9 unambiguous when the die is viewed at an angle.
  context.fillStyle = D20_CONFIG.visual.labelUnderlineColor
  context.fillRect(
    D20_CONFIG.visual.underlineX,
    D20_CONFIG.visual.underlineY,
    D20_CONFIG.visual.underlineWidth,
    D20_CONFIG.visual.underlineHeight,
  )

  return canvas
}

/**
 * Aligns the requested face with world-up and then rotates it around its
 * normal so the face label's local +Y points toward the camera's screen-up.
 */
const quaternionForTopFace = (face: Face) => {
  const alignNormal = new THREE.Quaternion().setFromUnitVectors(face.normal, UP)

  const labelUpWorld = face.labelUp.clone().applyQuaternion(alignNormal)
  labelUpWorld.addScaledVector(UP, -labelUpWorld.dot(UP)).normalize()

  const twist = Math.atan2(
    new THREE.Vector3().crossVectors(labelUpWorld, VIEW_UP).dot(UP),
    labelUpWorld.dot(VIEW_UP),
  )

  return new THREE.Quaternion()
    .setFromAxisAngle(UP, twist)
    .multiply(alignNormal)
    .normalize()
}

const getTopFace = (
  faces: Face[],
  rotation: THREE.Quaternion,
  transformedNormal = new THREE.Vector3(),
) => {
  let bestNumber = 1
  let bestScore = -Infinity

  faces.forEach((face) => {
    const score = transformedNormal.copy(face.normal).applyQuaternion(rotation).dot(UP)
    if (score > bestScore) {
      bestNumber = face.number
      bestScore = score
    }
  })

  return { number: bestNumber, score: bestScore }
}

/**
 * Builds Cannon's convex hull from the exact same triangles used by Three.js.
 * Face winding is corrected to point outwards before passing it to Cannon.
 */
const makePhysicsHull = (geometry: THREE.BufferGeometry) => {
  const positions = geometry.getAttribute('position')
  const vertices: CANNON.Vec3[] = []
  const vertexMap = new Map<string, number>()
  const polygons: number[][] = []

  for (let index = 0; index < positions.count; index += 3) {
    const points = [0, 1, 2].map((corner) =>
      new THREE.Vector3().fromBufferAttribute(positions, index + corner),
    )

    const normal = points[1]
      .clone()
      .sub(points[0])
      .cross(points[2].clone().sub(points[0]))

    const center = points[0].clone().add(points[1]).add(points[2])
    const winding = normal.dot(center) >= 0 ? [0, 1, 2] : [0, 2, 1]
    const polygon: number[] = []

    winding.forEach((corner) => {
      const point = points[corner]
      const key = `${point.x.toFixed(6)},${point.y.toFixed(6)},${point.z.toFixed(6)}`

      let mappedIndex = vertexMap.get(key)
      if (mappedIndex === undefined) {
        mappedIndex = vertices.length
        vertexMap.set(key, mappedIndex)
        vertices.push(new CANNON.Vec3(point.x, point.y, point.z))
      }

      polygon.push(mappedIndex)
    })

    polygons.push(polygon)
  }

  return new CANNON.ConvexPolyhedron({ vertices, faces: polygons })
}

export default function D20Die({ result, rolling, onResult }: D20DieProps) {
  const hostRef = useRef<HTMLDivElement>(null)
  const stateRef = useRef({ rolling, result, onResult })

  stateRef.current = { rolling, result, onResult }

  useEffect(() => {
    const host = hostRef.current
    if (!host) return

    const scene = new THREE.Scene()

    const camera = new THREE.PerspectiveCamera(
      D20_CONFIG.camera.fov,
      1,
      D20_CONFIG.camera.near,
      D20_CONFIG.camera.far,
    )
    camera.up.copy(VIEW_UP)
    camera.position.set(
      D20_CONFIG.camera.position.x,
      D20_CONFIG.camera.position.y,
      D20_CONFIG.camera.position.z,
    )
    camera.lookAt(0, 0, 0)

    const renderer = new THREE.WebGLRenderer({
      alpha: true,
      antialias: D20_CONFIG.visual.antialias,
      powerPreference: D20_CONFIG.visual.powerPreference,
    })
    renderer.setPixelRatio(
      Math.min(window.devicePixelRatio || 1, D20_CONFIG.camera.maxPixelRatio),
    )
    renderer.outputColorSpace = THREE.SRGBColorSpace
    renderer.setClearColor(0x000000, 0)
    host.appendChild(renderer.domElement)

    const die = new THREE.Group()
    scene.add(die)

    const geometry = new THREE.IcosahedronGeometry(D20_CONFIG.geometry.radius, 0)
    const faces = makeFaces(geometry)

    // Keep the die unfilled: EdgesGeometry draws only the 30 outer edges.
    // This restores the lightweight wireframe appearance without lit materials.
    const faceVisuals = new Map<number, FaceVisual>()

    faces.forEach((face) => {
      const texture = new THREE.CanvasTexture(makeNumberCanvas(face.number))
      texture.colorSpace = THREE.SRGBColorSpace
      texture.generateMipmaps = false
      texture.minFilter = THREE.LinearFilter
      texture.magFilter = THREE.LinearFilter
      texture.anisotropy = 1

      const faceRotation = new THREE.Quaternion().setFromUnitVectors(
        LOCAL_FORWARD,
        face.normal,
      )
      // Move overlays clearly off the face plane to prevent depth-buffer
      // fighting with wireframe edges and other nearly coplanar overlays.
      const faceOffset = face.center.clone().addScaledVector(face.normal, D20_CONFIG.visual.faceOffset)

      const badgeMaterial = new THREE.MeshBasicMaterial({
        color: D20_CONFIG.visual.badgeColor,
        transparent: true,
        opacity: D20_CONFIG.visual.badgeOpacity,
        side: THREE.DoubleSide,
        depthWrite: false,
        polygonOffset: true,
        polygonOffsetFactor: D20_CONFIG.visual.badgePolygonOffset,
        polygonOffsetUnits: D20_CONFIG.visual.badgePolygonOffset,
      })
      const labelMaterial = new THREE.MeshBasicMaterial({
        map: texture,
        transparent: true,
        alphaTest: D20_CONFIG.visual.alphaTest,
        opacity: 1,
        depthWrite: false,
        depthTest: true,
        polygonOffset: true,
        polygonOffsetFactor: D20_CONFIG.visual.labelPolygonOffset,
        polygonOffsetUnits: D20_CONFIG.visual.labelPolygonOffset,
        side: THREE.DoubleSide,
      })

      const badge = new THREE.Mesh(new THREE.CircleGeometry(
        D20_CONFIG.visual.badgeRadius,
        D20_CONFIG.visual.badgeSegments,
      ), badgeMaterial)
      const label = new THREE.Mesh(new THREE.PlaneGeometry(
        D20_CONFIG.visual.labelPlaneSize,
        D20_CONFIG.visual.labelPlaneSize,
      ), labelMaterial)

      badge.position.copy(faceOffset)
      badge.quaternion.copy(faceRotation)

      label.position
        .copy(faceOffset)
        .addScaledVector(face.normal, D20_CONFIG.visual.labelOffset)
      label.quaternion.copy(faceRotation)
      badge.renderOrder = 2
      label.renderOrder = 3

      die.add(badge, label)
      faceVisuals.set(face.number, { badge: badgeMaterial, label: labelMaterial })
    })

    const edgesMaterial = new THREE.LineBasicMaterial({
      color: D20_CONFIG.visual.edgeColor,
      transparent: true,
      opacity: D20_CONFIG.visual.edgeOpacity,
      depthWrite: false,
    })
    const edges = new THREE.LineSegments(
      new THREE.EdgesGeometry(geometry),
      edgesMaterial,
    )
    edges.renderOrder = 1
    die.add(edges)

    // No scene lights: wireframe, badges and labels all use unlit materials.

    // ------------------------------ Physics ------------------------------

    const world = new CANNON.World({
      gravity: new CANNON.Vec3(0, -D20_CONFIG.physics.gravity, 0),
    })
    world.allowSleep = D20_CONFIG.physics.allowSleep
    world.broadphase = new CANNON.SAPBroadphase(world)

    const solver = new CANNON.GSSolver()
    solver.iterations = D20_CONFIG.physics.solverIterations
    solver.tolerance = D20_CONFIG.physics.solverTolerance
    world.solver = solver

    const dieMaterial = new CANNON.Material('d20')
    const tableMaterial = new CANNON.Material('table')

    const physicsHull = makePhysicsHull(geometry)
    const body = new CANNON.Body({
      mass: D20_CONFIG.physics.mass,
      shape: physicsHull,
      material: dieMaterial,
      linearDamping: D20_CONFIG.physics.linearDamping,
      angularDamping: D20_CONFIG.physics.angularDamping,
      allowSleep: D20_CONFIG.physics.allowSleep,
      sleepTimeLimit: D20_CONFIG.physics.sleepTimeLimit,
      sleepSpeedLimit: D20_CONFIG.physics.sleepSpeedLimit,
    })
    world.addBody(body)

    const floorBody = new CANNON.Body({
      mass: 0,
      shape: new CANNON.Plane(),
      material: tableMaterial,
    })
    floorBody.quaternion.setFromEuler(-Math.PI / 2, 0, 0)
    floorBody.position.set(0, D20_CONFIG.table.floorY, 0)
    world.addBody(floorBody)

    // Real static box colliders replace the old artificial center-pull forces.
    const wallBodies: CANNON.Body[] = []
    const wallCenterY = D20_CONFIG.table.floorY + D20_CONFIG.table.wallHeight / 2
    const wallHalfHeight = D20_CONFIG.table.wallHeight / 2
    const halfWallThickness = D20_CONFIG.table.wallThickness / 2

    const addWall = (
      halfExtents: CANNON.Vec3,
      position: CANNON.Vec3,
    ) => {
      const wall = new CANNON.Body({ mass: 0, material: tableMaterial })
      wall.addShape(new CANNON.Box(halfExtents))
      wall.position.copy(position)
      world.addBody(wall)
      wallBodies.push(wall)
    }

    // X-axis walls.
    addWall(
      new CANNON.Vec3(
        halfWallThickness,
        wallHalfHeight,
        D20_CONFIG.table.depth / 2 + D20_CONFIG.table.wallThickness,
      ),
      new CANNON.Vec3(D20_CONFIG.table.width / 2 + halfWallThickness, wallCenterY, 0),
    )
    addWall(
      new CANNON.Vec3(
        halfWallThickness,
        wallHalfHeight,
        D20_CONFIG.table.depth / 2 + D20_CONFIG.table.wallThickness,
      ),
      new CANNON.Vec3(-D20_CONFIG.table.width / 2 - halfWallThickness, wallCenterY, 0),
    )

    // Z-axis walls. Their length overlaps the X-axis walls at the corners.
    addWall(
      new CANNON.Vec3(
        D20_CONFIG.table.width / 2 + D20_CONFIG.table.wallThickness,
        wallHalfHeight,
        halfWallThickness,
      ),
      new CANNON.Vec3(0, wallCenterY, D20_CONFIG.table.depth / 2 + halfWallThickness),
    )
    addWall(
      new CANNON.Vec3(
        D20_CONFIG.table.width / 2 + D20_CONFIG.table.wallThickness,
        wallHalfHeight,
        halfWallThickness,
      ),
      new CANNON.Vec3(0, wallCenterY, -D20_CONFIG.table.depth / 2 - halfWallThickness),
    )

    world.addContactMaterial(
      new CANNON.ContactMaterial(dieMaterial, tableMaterial, {
        friction: D20_CONFIG.physics.friction,
        restitution: D20_CONFIG.physics.restitution,
      }),
    )

    let wallsEnabled = true
    const setWallsEnabled = (enabled: boolean) => {
      if (wallsEnabled === enabled) return

      if (enabled) {
        wallBodies.forEach((wall) => world.addBody(wall))
      } else {
        wallBodies.forEach((wall) => world.removeBody(wall))
      }

      wallsEnabled = enabled
    }

    // ------------------------------- State -------------------------------

    const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)')

    let animationFrame = 0
    let lastFrameTime = 0
    let accumulator = 0
    let elapsed = 0
    let stableFor = 0
    let wallReleaseFor = 0
    let resultReported = false
    let wasRolling = false
    let hardRecoveryStarted = false

    let targetResult: number | null = null
    let targetFace: Face | null = null
    let settleFrom: THREE.Quaternion | null = null
    let settleStart = 0
    let settlePosition = new THREE.Vector3()
    let settleScale = 1

    const targetQuaternion = new THREE.Quaternion()
    const physicsQuaternion = new THREE.Quaternion()
    const ballastPoint = new THREE.Vector3()
    const ballastRelativePoint = new CANNON.Vec3()
    const ballastForce = new CANNON.Vec3()
    const alignmentTorque = new CANNON.Vec3()
    const alignmentAxis = new THREE.Vector3()
    const worldTargetNormal = new THREE.Vector3()
    const stabilityTargetNormal = new THREE.Vector3()
    const topFaceNormal = new THREE.Vector3()
    const faceTintNormal = new THREE.Vector3()

    const resize = () => {
      const width = Math.max(host.clientWidth, 1)
      const height = Math.max(host.clientHeight, 1)

      renderer.setSize(width, height, false)
      camera.aspect = width / height
      camera.updateProjectionMatrix()
    }

    const observer = new ResizeObserver(resize)
    observer.observe(host)
    resize()

    const syncDieFromPhysics = () => {
      die.position.set(body.position.x, body.position.y, body.position.z)
      die.quaternion.set(
        body.quaternion.x,
        body.quaternion.y,
        body.quaternion.z,
        body.quaternion.w,
      )
    }

    const setAllFaceOpacities = (opacity: number) => {
      faceVisuals.forEach((visual) => {
        visual.badge.opacity = opacity * D20_CONFIG.visual.badgeOpacity
        visual.label.opacity = opacity
      })
      edgesMaterial.opacity = opacity * D20_CONFIG.visual.edgeOpacity
    }

    // Tint underside labels darker. This preserves legibility while making it
    // visually obvious which side of the die is facing the camera.
    const updateFaceTints = () => {
      faces.forEach((face) => {
        const visual = faceVisuals.get(face.number)
        if (!visual) return

        const worldNormal = faceTintNormal.copy(face.normal).applyQuaternion(die.quaternion)
        const bottomAmount = smoothStep(
          (D20_CONFIG.visual.bottomTintStartDot - worldNormal.y) /
            (D20_CONFIG.visual.bottomTintStartDot + 1),
        )

        visual.label.color.copy(TOP_LABEL_TINT).lerp(BOTTOM_LABEL_TINT, bottomAmount)
      })
    }

    const showOnlyResultNumber = (value: number) => {
      faceVisuals.forEach((visual, number) => {
        visual.badge.opacity = 0
        visual.label.opacity = number === value ? 1 : 0
        if (number === value) visual.label.color.copy(TOP_LABEL_TINT)
      })
      edgesMaterial.opacity = D20_CONFIG.visual.revealEdgeOpacity
    }

    const showFinalPose = (value: number) => {
      const face = faces.find((candidate) => candidate.number === value)
      if (!face) return false

      targetResult = value
      targetFace = face
      targetQuaternion.copy(quaternionForTopFace(face))
      die.quaternion.copy(targetQuaternion)
      die.position.set(
        D20_CONFIG.reveal.finalPosition.x,
        D20_CONFIG.reveal.finalPosition.y,
        D20_CONFIG.reveal.finalPosition.z,
      )
      die.scale.setScalar(D20_CONFIG.reveal.finalScale)
      showOnlyResultNumber(value)
      resultReported = true
      return true
    }

    const beginRoll = (target: number) => {
      const face = faces.find((candidate) => candidate.number === target)

      if (!face) {
        console.error(`[D20Die] Invalid result received: ${target}. Expected an integer from 1 to 20.`)
        return
      }

      targetResult = target
      targetFace = face
      targetQuaternion.copy(quaternionForTopFace(face))

      elapsed = 0
      accumulator = 0
      stableFor = 0
      wallReleaseFor = 0
      hardRecoveryStarted = false
      setWallsEnabled(true)
      settleFrom = null
      settleStart = 0
      resultReported = false

      die.scale.setScalar(1)
      setAllFaceOpacities(1)

      // Every roll starts from an independent random orientation. The target
      // is NOT used to pre-align the die before the physical throw.
      const launchQuaternion = randomUnitQuaternion()
      body.position.set(
        D20_CONFIG.throw.startPosition.x,
        D20_CONFIG.throw.startPosition.y,
        D20_CONFIG.throw.startPosition.z,
      )
      body.quaternion.set(
        launchQuaternion.x,
        launchQuaternion.y,
        launchQuaternion.z,
        launchQuaternion.w,
      )

      body.velocity.set(
        randomBetween(D20_CONFIG.throw.velocityX.min, D20_CONFIG.throw.velocityX.max),
        randomBetween(D20_CONFIG.throw.velocityY.min, D20_CONFIG.throw.velocityY.max),
        randomBetween(D20_CONFIG.throw.velocityZ.min, D20_CONFIG.throw.velocityZ.max),
      )
      // Moderate initial spin keeps the throw energetic without making it frantic.
      body.angularVelocity.set(
        randomBetween(D20_CONFIG.throw.angularVelocityX.min, D20_CONFIG.throw.angularVelocityX.max) *
          (Math.random() < 0.5 ? -1 : 1),
        randomBetween(D20_CONFIG.throw.angularVelocityY.min, D20_CONFIG.throw.angularVelocityY.max) *
          (Math.random() < 0.5 ? -1 : 1),
        randomBetween(D20_CONFIG.throw.angularVelocityZ.min, D20_CONFIG.throw.angularVelocityZ.max) *
          (Math.random() < 0.5 ? -1 : 1),
      )

      body.force.set(0, 0, 0)
      body.torque.set(0, 0, 0)
      body.wakeUp()
      body.updateAABB()
      body.updateInertiaWorld(true)

      body.previousPosition.copy(body.position)
      body.interpolatedPosition.copy(body.position)
      body.previousQuaternion.copy(body.quaternion)
      body.interpolatedQuaternion.copy(body.quaternion)

      syncDieFromPhysics()
      updateFaceTints()
    }

    /**
     * Adds a gradually increasing virtual ballast load at the centre of the
     * face opposite the requested result. A downward force at that offset
     * creates the physical torque that makes the requested face turn upward.
     *
     * A low-gain alignment torque supplements the ballast near the end of the
     * roll and prevents an exactly upside-down target normal from becoming a
     * zero-cross-product deadlock. Angular damping is increased during landing.
     */
    const applyTargetBias = (stepSeconds: number) => {
      if (!targetFace) return

      elapsed += stepSeconds * 1000

      // No delay: the requested face is influenced from the very first
      // fixed physics step. The quadratic start of smoothStep makes that
      // influence extremely small at first and ramps it without a visible kick.
      const biasProgress = smoothStep(elapsed / D20_CONFIG.bias.rampMs)
      const landingProgress = smoothStep(
        (elapsed - D20_CONFIG.bias.landingStartMs) /
          D20_CONFIG.bias.landingRampMs,
      )
      const recoveryProgress = smoothStep(
        (elapsed - D20_CONFIG.bias.recoveryStartMs) /
          D20_CONFIG.bias.recoveryRampMs,
      )

      const ballastMultiplier =
        D20_CONFIG.bias.ballastMultiplier * biasProgress +
        D20_CONFIG.bias.landingBallastMultiplier * landingProgress +
        D20_CONFIG.bias.recoveryBallastMultiplier * recoveryProgress

      if (ballastMultiplier > 0) {
        physicsQuaternion.set(
          body.quaternion.x,
          body.quaternion.y,
          body.quaternion.z,
          body.quaternion.w,
        )

        // The opposite face's centroid is a local vector from the centre of
        // mass. Convert that offset to world axes before passing it to Cannon.
        ballastPoint.copy(targetFace.center).negate().applyQuaternion(physicsQuaternion)

        ballastForce.set(
          0,
          -body.mass * D20_CONFIG.physics.gravity * ballastMultiplier,
          0,
        )

        ballastRelativePoint.set(ballastPoint.x, ballastPoint.y, ballastPoint.z)
        body.applyForce(ballastForce, ballastRelativePoint)
      }

      physicsQuaternion.set(
        body.quaternion.x,
        body.quaternion.y,
        body.quaternion.z,
        body.quaternion.w,
      )

      worldTargetNormal
        .copy(targetFace.normal)
        .applyQuaternion(physicsQuaternion)
        .normalize()

      alignmentAxis.crossVectors(worldTargetNormal, UP)
      const dot = THREE.MathUtils.clamp(worldTargetNormal.dot(UP), -1, 1)
      const sine = alignmentAxis.length()
      const angle = Math.atan2(sine, dot)

      if (sine > D20_CONFIG.bias.deadlockEpsilon) {
        alignmentAxis.divideScalar(sine)
      } else if (dot < 0) {
        // At exactly 180 degrees the cross product is zero. Use the printed
        // face's tangent axis as a deterministic direction out of that state.
        alignmentAxis
          .copy(targetFace.labelUp)
          .applyQuaternion(physicsQuaternion)
          .normalize()
      } else {
        alignmentAxis.set(0, 0, 0)
      }

      const alignmentStrength =
        D20_CONFIG.bias.alignmentStrength * biasProgress +
        D20_CONFIG.bias.landingAlignmentStrength * landingProgress +
        D20_CONFIG.bias.recoveryAlignmentStrength * recoveryProgress

      const torqueMagnitude = Math.min(
        angle * alignmentStrength,
        D20_CONFIG.bias.maxAlignmentTorque,
      )

      alignmentTorque.set(
        alignmentAxis.x * torqueMagnitude,
        alignmentAxis.y * torqueMagnitude,
        alignmentAxis.z * torqueMagnitude,
      )

      if (landingProgress > 0) {
        const damping =
          D20_CONFIG.bias.baseAngularDamping +
          D20_CONFIG.bias.landingAngularDamping * landingProgress +
          D20_CONFIG.bias.recoveryAngularDamping * recoveryProgress

        alignmentTorque.x -= body.angularVelocity.x * damping
        alignmentTorque.y -= body.angularVelocity.y * damping
        alignmentTorque.z -= body.angularVelocity.z * damping
      }

      body.applyTorque(alignmentTorque)
    }

    const startReveal = (time: number) => {
      settleFrom = die.quaternion.clone()
      settlePosition.copy(die.position)
      settleScale = die.scale.x
      settleStart = time
    }

    const animate = (time: number) => {
      animationFrame = requestAnimationFrame(animate)

      const frameDelta = lastFrameTime
        ? Math.min((time - lastFrameTime) / 1000, D20_CONFIG.physics.maxFrameDelta)
        : 0
      lastFrameTime = time

      const current = stateRef.current

      // A new false -> true transition starts a new throw even if the backend
      // returns the same number as on the previous throw.
      if (
        current.rolling &&
        current.result !== null &&
        (!wasRolling || targetResult !== current.result)
      ) {
        if (reducedMotion.matches) {
          if (showFinalPose(current.result)) current.onResult(current.result)
        } else {
          beginRoll(current.result)
        }
      }

      wasRolling = current.rolling

      // A static result supplied while the component is not rolling is shown
      // directly. This path is not used to finish an active physical roll.
      if (
        !current.rolling &&
        current.result !== null &&
        targetResult !== current.result
      ) {
        showFinalPose(current.result)
      }

      if (settleFrom && targetFace && targetResult !== null && !resultReported) {
        const progress = Math.min((time - settleStart) / D20_CONFIG.reveal.durationMs, 1)
        const eased = progress * progress * (3 - 2 * progress)

        die.quaternion.copy(settleFrom).slerp(targetQuaternion, eased)
        die.position.copy(settlePosition).lerp(FINAL_POSITION, eased)
        die.scale.setScalar(THREE.MathUtils.lerp(settleScale, D20_CONFIG.reveal.finalScale, eased))

        faceVisuals.forEach((visual, number) => {
          // During the reveal, the die shell, badges and every other label
          // disappear. Only the winning number remains visible at the end.
          visual.badge.opacity = D20_CONFIG.visual.badgeOpacity * (1 - eased)
          visual.label.opacity = number === targetResult ? 1 : 1 - eased

          if (number === targetResult) {
            visual.label.color.copy(TOP_LABEL_TINT)
          }
        })
        edgesMaterial.opacity = THREE.MathUtils.lerp(
          D20_CONFIG.visual.edgeOpacity,
          D20_CONFIG.visual.revealEdgeOpacity,
          eased,
        )

        if (progress >= 1) {
          die.quaternion.copy(targetQuaternion)
          die.position.set(
            D20_CONFIG.reveal.finalPosition.x,
            D20_CONFIG.reveal.finalPosition.y,
            D20_CONFIG.reveal.finalPosition.z,
          )
          die.scale.setScalar(D20_CONFIG.reveal.finalScale)
          showOnlyResultNumber(targetResult)

          resultReported = true
          settleFrom = null
          current.onResult(targetResult)
        }
      } else if (
        current.rolling &&
        targetFace &&
        targetResult !== null &&
        !resultReported
      ) {
        accumulator += frameDelta
        let substeps = 0

        // Apply the ballast and control torque on every fixed physics step.
        // This avoids Cannon clearing force accumulators between substeps.
        while (
          accumulator >= D20_CONFIG.physics.fixedStep &&
          substeps < D20_CONFIG.physics.maxSubstepsPerFrame &&
          !settleFrom
        ) {
          applyTargetBias(D20_CONFIG.physics.fixedStep)
          world.step(D20_CONFIG.physics.fixedStep)
          accumulator -= D20_CONFIG.physics.fixedStep
          substeps += 1

          syncDieFromPhysics()
          updateFaceTints()

          const linearSpeedSq = body.velocity.lengthSquared()
          const angularSpeedSq = body.angularVelocity.lengthSquared()
          const slowEnoughToReleaseWalls =
            elapsed >= D20_CONFIG.walls.releaseMinMs &&
            linearSpeedSq <= D20_CONFIG.walls.releaseLinearSpeedSq &&
            angularSpeedSq <= D20_CONFIG.walls.releaseAngularSpeedSq

          wallReleaseFor = slowEnoughToReleaseWalls
            ? wallReleaseFor + D20_CONFIG.physics.fixedStep * 1000
            : 0

          // A die resting against a wall can no longer build enough momentum
          // to escape. Remove the walls after it has remained slow for a bit;
          // the floor stays active, so gravity can complete the landing.
          if (wallsEnabled && wallReleaseFor >= D20_CONFIG.walls.releaseHoldMs) {
            setWallsEnabled(false)
            body.wakeUp()
          }

          // Absolute watchdog: release the walls first, then use a smooth
          // visual settle only if the physical simulation still cannot finish.
          if (elapsed >= D20_CONFIG.recovery.hardTimeoutMs && !hardRecoveryStarted) {
            hardRecoveryStarted = true
            setWallsEnabled(false)
            startReveal(time)
            break
          }

          const topFace = getTopFace(faces, die.quaternion, topFaceNormal)
          stabilityTargetNormal
            .copy(targetFace.normal)
            .applyQuaternion(die.quaternion)

          const isTargetStable =
            topFace.number === targetResult &&
            stabilityTargetNormal.dot(UP) >= D20_CONFIG.stability.targetFaceDot &&
            body.velocity.lengthSquared() <= D20_CONFIG.stability.linearSpeedSq &&
            body.angularVelocity.lengthSquared() <= D20_CONFIG.stability.angularSpeedSq

          stableFor = isTargetStable
            ? stableFor + D20_CONFIG.physics.fixedStep * 1000
            : 0

          // Sleeping on a wrong face must not count as a completed roll.
          if (
            body.sleepState === CANNON.Body.SLEEPING &&
            !isTargetStable
          ) {
            body.wakeUp()
          }

          // Only the requested face being physically uppermost and stable can
          // enter the reveal animation. Sleeping or a timeout alone is never
          // accepted as a result.
          if (stableFor >= D20_CONFIG.stability.stableMs) {
            startReveal(time)
          }
        }

        // If a tab was suspended, discard excess backlog instead of trying to
        // simulate an unbounded number of frames on resume.
        if (substeps === D20_CONFIG.physics.maxSubstepsPerFrame) accumulator = 0
      }

      renderer.render(scene, camera)
    }

    animationFrame = requestAnimationFrame(animate)

    return () => {
      cancelAnimationFrame(animationFrame)
      observer.disconnect()

      world.removeBody(body)
      world.removeBody(floorBody)
      if (wallsEnabled) wallBodies.forEach((wall) => world.removeBody(wall))

      geometry.dispose()
      edges.geometry.dispose()
      ;(edges.material as THREE.Material).dispose()

      die.traverse((object) => {
        if (!(object instanceof THREE.Mesh)) return

        object.geometry.dispose()

        if (Array.isArray(object.material)) {
          object.material.forEach((material) => {
            const faceMaterial = material as THREE.MeshBasicMaterial
            faceMaterial.map?.dispose()
            faceMaterial.dispose()
          })
        } else {
          const material = object.material as THREE.MeshBasicMaterial
          material.map?.dispose()
          material.dispose()
        }
      })

      renderer.dispose()
      renderer.domElement.remove()
    }
  }, [])

  return (
    <div
      className={`d20-canvas ${rolling ? 'is-rolling' : ''}`}
      ref={hostRef}
      aria-hidden="true"
    />
  )
}
