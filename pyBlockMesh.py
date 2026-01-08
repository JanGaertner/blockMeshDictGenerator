import numpy as np
import os
from collections import Counter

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
        f.write(") simpleGrading (1 1 1)\n")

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
            alpha2: float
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

    def _pointInBox(self,point: Point):
        """Checks if the point is in the box"""

        if (
                point.x > self.p1.x and point.x < self.p2.x 
            and point.y > self.p1.y and point.y < self.p2.y
            and point.z > self.p1.z and point.z < self.p2.z
        ):
            return True
        else:
            return False

    def __init__(self):
        self.p1 = Point(0,0,0)
        self.p2 = Point(0,0,0)
        return
    
    def update(self,p1,p2):
        for i in range(3):
            self.p1[i] = min(p1[i],p2[i])
            self.p2[i] = max(p1[i],p2[i])

    def contains(self,face,points):
        """Check if the face is within the boundary box"""

        # If all points of the face are in the box
        faceInBBox = True
        for i in face.vInd:
            p = points[i]
            if not self._pointInBox(p):
                faceInBBox = False
                break
        return faceInBBox
    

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
    
    
    # Define the inner radius 
    ir1 = 0.85*r1
    ir2 = 0.85*r2

    for alpha in [0,90,180,270]:
        blocks.append(
            Cylinder(origin,axis,length,r1,r2,ir1,ir2,alpha,alpha+90))
        
        # Modify the inner edges
        midAngle = 0.5*(blocks[-1].alpha1 + blocks[-1].alpha2)
        blocks[-1]._edges.clear()
        
        for vInd0,vInd1,r,z in zip([0,4,3,7],[1,5,2,6],[0.9*ir1,0.9*ir2,r1,r2],[0,length,0,length]):
            blocks[-1]._edges.append(Arc())
            blocks[-1]._edges[-1].vInd0 = blocks[-1].vInd[vInd0]
            blocks[-1]._edges[-1].vInd1 = blocks[-1].vInd[vInd1]
            blocks[-1]._edges[-1].mid_point = Point(
                        np.cos(midAngle)*r,
                        -1.0*np.sin(midAngle)*r,
                        z)
            transformPoints(blocks[-1]._edges[-1].mid_point,blocks[-1].origin,blocks[-1].axis)


        # Set the number of axial cells
        blocks[-1].num_cells = np.array(
            [num_circumferential_cells,
             0.3*r1/radial_cell_size,
             num_axial_cells]
             ,dtype=int)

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

    

def setBoundary(boundary_id: IdSet,blocks,points,patch_name,**kwargs):
    """Set the boundary of the blocks"""

    # Select type of boundary selection
    # Each type defines a boundaryVolume, adding all block faces in that
    # volume to the boundary.
    bVol = BBox()
    if "box" in kwargs:
        bVol.update(kwargs['box'][0],kwargs['box'][1])
    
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




    