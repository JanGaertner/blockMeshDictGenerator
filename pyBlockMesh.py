import numpy as np
import os
from collections import Counter
import math
from typing import List, Union

class Point():
    def __init__(self,x,y,z):
        self.pos = [x,y,z]
    
    @property
    def x(self):
        return self.pos[0]

    @property
    def y(self):
        return self.pos[1]
    
    @property
    def z(self):
        return self.pos[2]
    
    def transform(self,A):
        self.pos = np.dot(A,np.array(self.pos))
        return self

    def write(self,f):
        f.write(self.__str__())

    def __getitem__(self, key):
        return self.pos[key]

    def __setitem__(self, key, value):
        self.pos[key] = value

    def __str__(self):
        return f'({self.x:12.7g} {self.y:12.7g} {self.z:12.7g})'
    
    def __add__(self,other):
        return Point(
            self.pos[0] + other[0],
            self.pos[1] + other[1],
            self.pos[2] + other[2]
        )

    def __iadd__(self, other):
        self.pos[0] += other[0]
        self.pos[1] += other[1]
        self.pos[2] += other[2]
        return self
    
    def __sub__(self,other):
        return Point(
            self.pos[0] - other[0],
            self.pos[1] - other[1],
            self.pos[2] - other[2]
        )

    def __isub__(self, other):
        self.pos[0] -= other[0]
        self.pos[1] -= other[1]
        self.pos[2] -= other[2]
        return self

    def __eq__(self, other):
        tol = 1e-10
        if np.abs(self.x-other.x) < tol and np.abs(self.y-other.y) < tol and np.abs(self.z-other.z) < tol:
            return True
        return False

class Face():
    def __init__(self):
        self.vInd = []
        # The vertex index vInd refers to the block point list -- block.points
        # If set to false it refers to the external list
        self._block_local_point_list = True

    def __str__(self):
        str = "("
        for i in range(len(self.vInd)):
            str += f"{self.vInd[i]:d} "
        str += ")"
        return str

    def normal(self, points) -> Point:
        """
        Compute the outward normal vector of the face.

        The normal is calculated using the cross product of two
        non-parallel edges defined by the first three vertices.

        Parameters
        ----------
        points : list[Point]
            Point list referenced by vInd (block-local or global).

        Returns
        -------
        Point
            Unit normal vector as a Point class (shape: (3,)).

        Notes
        -----
        - The direction of the normal depends on vertex ordering.
        - Assumes the face is planar and quadrilateral.
        """

        if len(self.vInd) != 4:
            raise ValueError("Face normal requires exactly 4 vertices.")

        # Extract vertices
        p0 = np.array(points[self.vInd[0]].pos, dtype=float)
        p1 = np.array(points[self.vInd[1]].pos, dtype=float)
        p2 = np.array(points[self.vInd[2]].pos, dtype=float)

        # Edge vectors
        e1 = p1 - p0
        e2 = p2 - p0

        # Cross product gives normal
        n = np.cross(e1, e2)

        norm = np.linalg.norm(n)
        if norm == 0.0:
            raise ValueError("Degenerate face: normal vector has zero length.")

        norm_n = n / norm

        return Point(norm_n[0],norm_n[1],norm_n[2])

    def write(self,f):
        f.write(self.__str__())
    
    def __eq__(self, other):
        return (
            Counter(self.vInd) == Counter(other.vInd) 
            and self._block_local_point_list == other._block_local_point_list)

    def __hash__(self):
        return hash((tuple(sorted(self.vInd)), self._block_local_point_list))

class Arc():
    """Connects two vertices with an arc"""
    def __init__(self):
        self.vInd0 = -1
        self.vInd1 = -1
        self.mid_point = Point(0,0,0)
        # The vertex index vInd refers to the block point list -- block.points
        # If set to false it refers to the external list
        self._block_local_point_list = True
    
    def __eq__(self, other):
        return {self.vInd0, self.vInd1} == {other.vInd0, other.vInd1}

    def __hash__(self):
        return hash(frozenset((self.vInd0,self.vInd1)))
    
    def write(self,f):
        f.write(f"\tarc {self.vInd0:5d} {self.vInd1:5d} {self.mid_point}\n")

    def __str__(self):
        return f"\tarc {self.vInd0:5d} {self.vInd1:5d} {self.mid_point}\n"


class Block():
    def __init__(self):
        self.points = []
        self.vInd = []
        self.faces = [Face() for _ in range(6)]
        self.num_cells = [10,10,10]
        self.boundary_patch_id = [-2 for _ in range(6)] # -2 is unset; -1 is internal
        self._edges = []
        self._grading = [1,1,1]

    def update_faces(self):
        """Updates the face list to the external point list"""
        for face in self.faces:
            if face._block_local_point_list:
                for i in range(len(face.vInd)):
                    face.vInd[i] = self.vInd[face.vInd[i]]
                face._block_local_point_list = False

    def update_edges(self):
        """Updates the edge list to the external point list"""
        for edge in self.edges:
            if edge._block_local_point_list:
                edge.vInd0 = self.vInd[edge.vInd0]
                edge.vInd1 = self.vInd[edge.vInd1]
                edge._block_local_point_list = False



    def write(self,f):
        f.write("hex (")
        for v in self.vInd:
            f.write(f'{v:g} ')
        f.write(") (")
        for cells in self.num_cells:
            f.write(f'{cells:g} ')
        f.write(f") simpleGrading (")
        f.write(f"{self._grading[0]} {self._grading[1]} {self._grading[2]}")
        f.write(")\n")

    @property
    def edges(self):
        return self._edges


class Cylinder(Block):

    def _genBlock(self):
        # Generate the vertices
        # Note: the vertices always start from the x,z, plane
        #       of the block local coordinate system
        for z,rIn,rOut in zip([0,self.L],[self.r1In,self.r2In],[self.r1,self.r2]):
            self.points.append(
                Point(
                    np.cos(self.alpha1)*rIn,
                    -1.0*np.sin(self.alpha1)*rIn,
                    z)
                )

            self.points.append(
                Point(
                    np.cos(self.alpha2)*rIn,
                    -1.0*np.sin(self.alpha2)*rIn,
                    z)
                )
            
            self.points.append(
                Point(
                    np.cos(self.alpha2)*rOut,
                    -1.0*np.sin(self.alpha2)*rOut,
                    z)
                )
            
            self.points.append(
                Point(
                    np.cos(self.alpha1)*rOut,
                    -1.0*np.sin(self.alpha1)*rOut,
                    z)
                )

        self.vInd = [0,1,2,3,4,5,6,7]

        # Generate the faces
        self.faces[0].vInd = [0,1,2,3]
        self.faces[1].vInd = [7,6,5,4]
        self.faces[2].vInd = [1,5,6,2]
        self.faces[3].vInd = [2,6,7,3]
        self.faces[4].vInd = [0,3,7,4]
        self.faces[5].vInd = [0,4,5,1]

        transformPoints(self.points,self.origin,self.axis)

        self._genEdges()


    def _genEdges(self):
        midAngle = 0.5*(self.alpha1 + self.alpha2)
        self._edges = []
        for vInd0,vInd1,r,z in zip([0,4,3,7],[1,5,2,6],[self.r1In,self.r2In,self.r1,self.r2],[0,self.L,0,self.L]):
            self._edges.append(Arc())
            self._edges[-1].vInd0 = self.vInd[vInd0]
            self._edges[-1].vInd1 = self.vInd[vInd1]
            self._edges[-1].mid_point = Point(
                        np.cos(midAngle)*r,
                        -1.0*np.sin(midAngle)*r,
                        z)
            transformPoints(self._edges[-1].mid_point,self.origin,self.axis)


    def __init__(
            self,
            origin : Point,
            axis : str,
            L : float,
            r1 : float,
            r2 : float,
            r1In : float,
            r2In : float,
            alpha1 : float,
            alpha2: float,
            **kwargs
        ) -> None:
        """
        Initialize a cylindrical block sector for OpenFOAM blockMesh.

        This class generates a single hexahedral block representing an
        angular sector of a hollow or solid cylinder. The block is defined
        in a local cylindrical coordinate system and then transformed
        into the global coordinate system.

        Parameters
        ----------
        origin : Point or array-like (3,)
            Global origin of the cylinder (center of the inlet face).
            All generated vertices are translated relative to this point.

        axis : str
            Axis along which the cylinder is extruded.
            Valid values are "x", "y", or "z".
            This controls how the local block coordinates are rotated.

        L : float
            Axial length of the cylinder (distance between inlet and outlet faces).

        r1 : float
            Outer radius at the inlet (z = 0 in local coordinates).

        r2 : float
            Outer radius at the outlet (z = L in local coordinates).
            Allows for conical or tapered cylinders.

        r1In : float
            Inner radius at the inlet.
            Set to 0.0 for a solid cylinder.

        r2In : float
            Inner radius at the outlet.
            Allows for tapered inner surfaces (annular sections).

        alpha1 : float
            Starting angle of the cylindrical sector, in degrees.

        alpha2 : float
            Ending angle of the cylindrical sector, in degrees.

        Keyword Arguments
        -----------------
        grading : 3xfloat in list
            Set the simple grading of the block
            Default [1,1,1]

        Notes
        -----
        - The block is always created with 8 vertices and 6 faces,
        following OpenFOAM hex block ordering.
        - Curved edges are generated automatically using OpenFOAM `arc`
        definitions to approximate circular geometry.
        - Angular coordinates are converted internally to radians.
        """
        super().__init__()
        self.origin = origin
        self.axis = axis
        self.L = L
        self.r1 = r1
        self.r2 = r2
        self.r1In = r1In
        self.r2In = r2In
        self.alpha1 = np.pi*alpha1/180.0
        self.alpha2 = np.pi*alpha2/180.0

        self._edges = []

        if "grading" in kwargs:
            self._grading = kwargs["grading"]

        self._genBlock()

    def setNeighbor(self,faceId,blockId):
        self.faceNeighbor[faceId] = blockId

class Box(Block):

    def _genBlock(self):
        # Generate the vertices
        # Note: the vertices always start from the x,z, plane
        #       of the block local coordinate system
        for z in [self.p1[2],self.p2[2]]:
            self.points.append(Point(self.p1[0],self.p1[1],z))
            self.points.append(Point(self.p2[0],self.p1[1],z))
            self.points.append(Point(self.p2[0],self.p2[1],z))
            self.points.append(Point(self.p1[0],self.p2[1],z))

        self.vInd = [0,1,2,3,4,5,6,7]

        # Generate the faces
        self.faces[0].vInd = [0,1,2,3]
        self.faces[1].vInd = [7,6,5,4]
        self.faces[2].vInd = [1,5,6,2]
        self.faces[3].vInd = [2,6,7,3]
        self.faces[4].vInd = [0,3,7,4]
        self.faces[5].vInd = [0,4,5,1]


    def __init__(self,p1,p2):
        """Initialize the box with two points"""
        super().__init__()
        self.p1 = p1
        self.p2 = p2

        # Ensure that p1 is the minimum and p2 is the maximum
        for i in range(3):
            p1[i] = min(p1[i],p2[i])
            p2[i] = max(p1[i],p2[i])


        self._edges = []

        self._genBlock()


    def setNeighbor(self,faceId,blockId):
        self.faceNeighbor[faceId] = blockId


class Tet(Block):

    def _genBlock(self):

        self.vInd = [0,1,2,3,4,5,6,7]

        # Generate the faces
        self.faces[0].vInd = [0,1,2,3]
        self.faces[1].vInd = [7,6,5,4]
        self.faces[2].vInd = [1,5,6,2]
        self.faces[3].vInd = [2,6,7,3]
        self.faces[4].vInd = [0,3,7,4]
        self.faces[5].vInd = [0,4,5,1]


    def __init__(
            self,
            v0 : Point,
            v1 : Point,
            v2 : Point,
            v3 : Point,
            v4 : Point,
            v5 : Point,
            v6 : Point,
            v7 : Point
        ) -> None:
        """
        Initialize a general hexahedral block using explicitly defined vertices.

        Despite the class name, this represents a standard OpenFOAM hex block
        (8 vertices, 6 faces), not a true tetrahedron. It is typically used
        to fill non-cylindrical regions such as the core of an O-grid or
        transition regions between blocks.

        Parameters
        ----------
        v0 ... v7 : Point
            The eight vertices defining the hexahedral block.
            The vertex ordering must follow OpenFOAM's hex convention:

                - v0–v3 : lower face (z-min or inlet)
                - v4–v7 : upper face (z-max or outlet)

            Consistent ordering is required to ensure correct face normals
            and block connectivity.

        Notes
        -----
        - No curved edges are generated in this block.
        - Faces are defined using the same topology as other Block-derived
        classes to ensure compatibility during block merging.
        """
        super().__init__()
        self.points.clear()
        self.points.append(v0)
        self.points.append(v1)
        self.points.append(v2)
        self.points.append(v3)
        self.points.append(v4)
        self.points.append(v5)
        self.points.append(v6)
        self.points.append(v7)

        self._edges = []

        self._genBlock()


    def setNeighbor(self,faceId,blockId):
        self.faceNeighbor[faceId] = blockId





class IdSet:
    def __init__(self):
        self._ids = {}
        self._counter = 0

    def getOrAdd(self, key):
        if key not in self._ids:
            self._ids[key] = self._counter
            self._counter += 1
        return self._ids[key]

    def get(self,key):
        return self._ids[key]

    def __repr__(self):
        return repr(self._ids)
    
    def __iter__(self):
        """Make the class iterable over keys."""
        return iter(self._ids)

    def __len__(self):
        """Optional: allow len(mySet) to return number of keys."""
        return len(self._ids)



class BBox():
    """Defines a bounding box in space by defining two points"""

    def pointInBox(self,point: Point):
        """Checks if the point is in the box"""

        if (
                point.x > self.p1.x and point.x < self.p2.x 
            and point.y > self.p1.y and point.y < self.p2.y
            and point.z > self.p1.z and point.z < self.p2.z
        ):
            return True
        else:
            return False

    def __init__(self,p1,p2,**kwargs) -> None:
        """
        Create bounding box coordinates and optionally specify normals of faces to ignore.

        This method sets the minimum and maximum coordinates of the bounding box using `p1` and `p2`.
        Additionally, you can provide a list of face normals for which faces should be **ignored**
        when calling `contains`. Normals can be specified as `Point` objects, lists, or tuples.
        Normals are normalized internally to unit vectors for consistent comparison.

        Parameters
        ----------
        p1 : array-like or Point
            One corner of the bounding box (will become the minimum corner).
        p2 : array-like or Point
            Opposite corner of the bounding box (will become the maximum corner).
        **kwargs :
            remove_face_normal : list of array-like or Point, optional
                Normals of faces that should be ignored. Each normal can be a `Point`,
                a list, or a tuple of 3 floats. Both the exact and opposite directions
                will be ignored in the `contains` method.
            remove_internal : list of other BBox
                Faces that are included in the internal box are not ignored
        
        Example
        -------
        bbox = BBox()
        bbox.update(
            p1=[0,0,0],
            p2=[1,1,1],
            remove_face_normal=[[0,0,1], [0,1,0]]
                )
        """
        self.p1 = Point(0,0,0)
        self.p2 = Point(0,0,0)
        self.remove_face_normal = []
        self.remove_internal = []

        for i in range(3):
            self.p1[i] = min(p1[i], p2[i])
            self.p2[i] = max(p1[i], p2[i])
        
        if "remove_face_normal" in kwargs:
            remove_face_normal_list = kwargs["remove_face_normal"]
            if not isinstance(remove_face_normal_list, list):
                raise TypeError("remove_face_normal must be a list")

            # Convert each entry to a normalized np.ndarray
            for n in remove_face_normal_list:
                # If input is a Point, convert to np array
                if isinstance(n, Point):
                    arr = np.array(n.pos, dtype=float)
                else:
                    # Assume list or tuple
                    arr = np.array(n, dtype=float)
                # Normalize the vector
                norm = np.linalg.norm(arr)
                if norm > 0:
                    arr /= norm
                self.remove_face_normal.append(arr)

        if "remove_internal" in kwargs:
            remove_internal_list = kwargs["remove_internal"]
            if not isinstance(remove_internal_list, list):
                self.remove_internal.append(remove_internal_list)
            else:
                self.remove_internal.extend(remove_internal_list)

        

    def contains(self, face, points: List["Point"]) -> bool:
        """Check if the face is within the bounding box and allowed by normal"""
        # Calculate the face normal
        n = face.normal(points)  # returns np.ndarray
        # Check if this normal is in the remove list (use allclose for floats)
        for remove_n in self.remove_face_normal:
            if np.allclose(n.pos, remove_n, atol=1e-8) or np.allclose(n.pos, -remove_n, atol=1e-8):
                # ignore face if normal matches (or is opposite)
                return False

        # If all points of the face are in the box
        for i in face.vInd:
            p = points[i]
            for box in self.remove_internal:
                if box.pointInBox(p):
                    return False
            if not self.pointInBox(p):
                return False
        return True
    

# ==============================================================================
# Functions 
# ==============================================================================

def transformPoints(points,origin,axis):
    # Rotate the coordinate system
    A = np.array([[1,0,0],[0,1,0],[0,0,1]])
    if axis == "x":
        A = np.array([[0,0,1],[0,1,0],[-1,0,0]])
    if axis == "y":
        A = np.array([[1,0,0],[0,0,1],[0,-1,0]])
    if isinstance(points,list):
        for i in range(len(points)):
            points[i].transform(A)
            points[i] = points[i] + origin
    else:
        points.transform(A)
        points += origin


def rotate_point(point, origin, axis, degrees):
    """
    Rotate a Point around an arbitrary axis through a given origin.

    Parameters
    ----------
    point : Point
        Point to rotate (modified in place)
    origin : array-like (3,)
        Origin of the rotation axis
    axis : array-like (3,)
        Direction vector of the rotation axis
    degrees : float
        Rotation angle in degrees
    """

    # Convert inputs to numpy arrays
    origin = np.asarray(origin, dtype=float)
    axis = np.asarray(axis, dtype=float)

    # Normalize axis
    axis /= np.linalg.norm(axis)

    # Translate point to axis origin
    point -= origin

    # Angle in radians
    theta = np.deg2rad(degrees)

    # Skew-symmetric cross-product matrix
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])

    # Rodrigues' rotation matrix
    R = (
        np.eye(3)
        + np.sin(theta) * K
        + (1 - np.cos(theta)) * (K @ K)
    )

    # Rotate using Point.transform
    point.transform(R)

    # Translate back
    point += origin


def rotate_points(points, origin, axis, degrees):
    """Rotate either a single point or list of points"""
    if isinstance(points,list):
        for i in range(len(points)):
            rotate_point(points[i],origin,axis,degrees)
    else:
        rotate_point(points,origin,axis,degrees)

def mergePointList(points,block):
    # Check if vertices overlap with existing points
    for i in range(8):
        foundPoint = False
        nPoints = len(points)
        for j in range(nPoints):
            if block.points[i] == points[j]:
                block.vInd[i] = j
                foundPoint = True
                break
        if not foundPoint:
            points.append(block.points[i])
            block.vInd[i] = len(points)-1
    block.update_faces()
    block.update_edges()


def mergeEdges(blocks):
    edge_set =set()
    for block in blocks:
        edges = block.edges
        for e in edges:
            edge_set.add(e)
    
    edge_list = []
    for e in edge_set:
        edge_list.append(e)
    return edge_list


def mergeBlocks(blocks,points):
    face_set = {}
    for block in blocks:
        mergePointList(points,block)
        for face in block.faces:
            if face in face_set:
                face_set[face] += 1
            else:
                face_set[face] = 1

    for block in blocks:
        # Loop over all the faces
        for face_id in range(len(block.faces)):
            # If more than one block has the same face, it is an internal face
            face = block.faces[face_id]
            if face_set[face] > 1:
                block.boundary_patch_id[face_id] = -1


def createPipeBlock(origin,axis,length,r1,r2,blocks,**kwargs):
    """
    Create an O-grid pipe geometry composed of multiple blockMesh blocks.

    This function generates:
      - Four cylindrical sector blocks forming the annular region
      - One central hexahedral block (Tet) filling the core (axis = "z")

    All generated blocks are appended in-place to the provided `blocks` list.

    Parameters
    ----------
    origin : Point
        Global origin of the pipe (center of inlet face).
    axis : str
        Pipe axis direction ("x", "y", or "z").
    length : float
        Axial length of the pipe.
    r1 : float
        Outer radius at the inlet.
    r2 : float
        Outer radius at the outlet.
    blocks : list[Block]
        List to which generated blocks are appended.

    Keyword Arguments
    -----------------
    axial_cell_size : float, optional
        Target axial cell size. Mutually exclusive with num_axial_cells.
    num_axial_cells : int, optional
        Number of axial cells.
    radial_cell_size : float
        Target radial cell size (required).
    num_circumferential_cells : int, optional
        Number of circumferential cells. If omitted, it is estimated.
    grading : list
        Three scalars to define the simple grading of the blocks
        
    Returns
    -------
    None
        Blocks are added directly to the `blocks` list.
    """
    
    if "axial_cell_size" in kwargs:
        axial_cell_size = kwargs["axial_cell_size"]
        num_axial_cells = length/axial_cell_size
    elif "num_axial_cells" in kwargs:
        num_axial_cells = kwargs["num_axial_cells"]
    else:
        raise ValueError("Provide either num_cell_size or axial_cell_size information")
    
    
    if "radial_cell_size" in kwargs:
        radial_cell_size = kwargs["radial_cell_size"]
    else:
        raise KeyError("Require radial_cell_size as input")

    if "num_circumferential_cells" in kwargs:
        num_circumferential_cells = kwargs["num_circumferential_cells"]
    else:
        num_circumferential_cells = 0.85*(2*r1)/radial_cell_size
    
    grading = [1,1,1]
    if "grading" in kwargs:
        grading = kwargs["grading"]

    # Define the inner radius 
    ir1 = 0.85*r1
    ir2 = 0.85*r2

    for alpha in [0,90,180,270]:
        block = Cylinder(origin,axis,length,r1,r2,ir1,ir2,alpha,alpha+90)
        
        # Modify the inner edges
        midAngle = 0.5*(block.alpha1 + block.alpha2)
        block._edges.clear()
        
        for vInd0,vInd1,r,z in zip([0,4,3,7],[1,5,2,6],[0.9*ir1,0.9*ir2,r1,r2],[0,length,0,length]):
            block._edges.append(Arc())
            block._edges[-1].vInd0 = block.vInd[vInd0]
            block._edges[-1].vInd1 = block.vInd[vInd1]
            block._edges[-1].mid_point = Point(
                        np.cos(midAngle)*r,
                        -1.0*np.sin(midAngle)*r,
                        z)
            transformPoints(block._edges[-1].mid_point,block.origin,block.axis)

        block._grading = grading

        # Set the number of axial cells
        block.num_cells = np.array(
            [num_circumferential_cells,
             0.3*r1/radial_cell_size,
             num_axial_cells]
             ,dtype=int)

        blocks.append(block)

    if axis == "z":
        # Generate the eight vertices
        v0 = Point(-ir1,  0, 0) + origin
        v1 = Point(  0,-ir1, 0) + origin
        v2 = Point( ir1, 0 , 0) + origin
        v3 = Point(  0, ir1, 0) + origin
        v4 = Point(-ir2,  0, length) + origin
        v5 = Point(  0,-ir2, length) + origin
        v6 = Point( ir2, 0 , length) + origin
        v7 = Point(  0, ir2, length) + origin


        blocks.append(Tet(v0,v1,v2,v3,v4,v5,v6,v7))

        blocks[-1].num_cells = np.array(
            [num_circumferential_cells,num_circumferential_cells,num_axial_cells],
            dtype=int)
        blocks[-1]._grading = grading

    

def setBoundary(boundary_id: IdSet,blocks,points,patch_name,**kwargs):
    """Set the boundary of the blocks"""

    # Select type of boundary selection
    # Each type defines a boundaryVolume, adding all block faces in that
    # volume to the boundary.
    # By default select everything
    if "box" in kwargs:
        bVol = kwargs["box"]
    
    # Loop over all blocks and faces
    for block in blocks:
        for face_id in range(len(block.faces)):
            face = block.faces[face_id]
            if block.boundary_patch_id[face_id] != -1 and bVol.contains(face,points):
                block.boundary_patch_id[face_id] = boundary_id.getOrAdd(patch_name)



def writeOpenFOAMHeader(f):
    f.write("/*--------------------------------*- C++ -*----------------------------------*\\ \n")
    f.write("| =========                 |                                                 | \n")
    f.write("| \\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           | \n")
    f.write("|  \\\    /   O peration     | Version:  v2406                                 | \n")
    f.write("|   \\\  /    A nd           | Website:  www.openfoam.com                      | \n")
    f.write("|    \\\/     M anipulation  |                                                 | \n")
    f.write("\*---------------------------------------------------------------------------*/ \n")
    f.write("FoamFile    \n")
    f.write("{ \n")
    f.write("    version     2.0; \n")
    f.write("    format      ascii; \n")
    f.write("    class       dictionary; \n")
    f.write("    object      blockMeshDict; \n")
    f.write("} \n")
    f.write("// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * // \n")


def writeBlockMeshFile(points,blocks,edges,boundary_set: IdSet,**kwargs):

    filePath = './'
    scale = 1.0
    if "filePath" in kwargs:
        filePath = kwargs['filePath']
    if "scale" in kwargs:
        scale = kwargs['scale']


    with open(os.path.join(filePath,"blockMeshDict"),"w") as f:
        writeOpenFOAMHeader(f)
        
        f.write(f"scale {scale:g};\n")

        # Write the points
        f.write("vertices\n(\n")
        for p in points:
            f.write("\t")
            p.write(f)
            f.write("\n")
        f.write(");\n")
        
        f.write("\nblocks\n(\n")
        for b in blocks:
            f.write("\t")
            b.write(f)
        f.write(");\n")


        f.write("edges\n")
        f.write("(\n")
        for e in edges:
            e.write(f)
        f.write(");\n")

        f.write("boundary\n")
        f.write("(\n")
        for boundary_patch_name in boundary_set:
            boundary_patch_id = boundary_set.get(boundary_patch_name)
            f.write(f'\t{boundary_patch_name}\n')
            f.write("\t{\n")
            f.write("\t\ttype\tpatch;\n")
            f.write("\t\tfaces\n")
            f.write("\t\t(\n")
            for block in blocks:
                for i in range(len(block.boundary_patch_id)):
                    if block.boundary_patch_id[i] == boundary_patch_id:
                        f.write(f'\t\t\t{block.faces[i]}\n')
            f.write("\t\t);\n")                        
            f.write("\t}\n")
        f.write(");\n")

        f.write("\n")





import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
from typing import List


def _set_axes_equal(ax):
    """
    Set equal scaling for a 3D axis.
    """
    limits = np.array([
        ax.get_xlim3d(),
        ax.get_ylim3d(),
        ax.get_zlim3d(),
    ])

    centers = limits.mean(axis=1)
    radius = 0.5 * np.max(limits[:, 1] - limits[:, 0])

    ax.set_xlim3d([centers[0] - radius, centers[0] + radius])
    ax.set_ylim3d([centers[1] - radius, centers[1] + radius])
    ax.set_zlim3d([centers[2] - radius, centers[2] + radius])

def visualize_blocks(blocks: List[Block]) -> None:
    """
    Visualize blockMesh blocks in 3D using matplotlib.

    The function plots:
      - All vertices as scatter points
      - Block edges as straight line segments

    Parameters
    ----------
    blocks : list[Block]
        List of Block objects to visualize.

    Notes
    -----
    - This visualization is geometric only (no cells).
    - Curved edges (arcs) are drawn as straight lines between vertices.
    """

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")

    # OpenFOAM hex edge connectivity
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
        (4, 5), (5, 6), (6, 7), (7, 4),  # top
        (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
    ]

    colors = plt.cm.rainbow(np.linspace(0, 1, len(blocks)))
    for block,color in zip(blocks,colors):
        # Extract block vertices
        pts = np.array([[p.x, p.y, p.z] for p in block.points])

        # Plot vertices
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=20,color=color)

        # Plot edges
        for i, j in edges:
            x = [pts[i, 0], pts[j, 0]]
            y = [pts[i, 1], pts[j, 1]]
            z = [pts[i, 2], pts[j, 2]]
            ax.plot(x, y, z,color=color)

    # Axis labels
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    # Equal aspect ratio
    _set_axes_equal(ax)

    plt.tight_layout()
    plt.show()




def calc_num_cells(
    edge_length: float,
    delta_s: float,
    grading: float
) -> int:
    """
    Calculate the number of cells for a given edge length and grading.
    """

    max_iter = 1000
    n_cell = 50

    for _ in range(max_iter):
        # First calculate the sum of the expansion
        sum_g = 0.0
        for k in range(n_cell - 1):
            sum_g += grading ** (float(k) / float(n_cell - 1))

        # Length of the first cell
        l0 = edge_length / sum_g

        # Update n_cell (same clamp logic as C++)
        delta_n = n_cell * (l0 - delta_s) / delta_s
        delta_n = max(min(delta_n, n_cell / 2.0), -n_cell / 2.0)

        n_cell += int(delta_n)

        # Convergence check
        if delta_s * 0.98 < l0 < delta_s * 1.02:
            break

    return n_cell

    