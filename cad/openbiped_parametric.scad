// OpenBiped Parametric Editable CAD (auto-generated from config/robot_spec.yaml)
// Open cleanly in OpenSCAD / FreeCAD to tweak dimensions or export modified components!
$fn = 48;

hip_offset_y = 105.00;
pelvis_xyz = [140.00, 210.00, 110.00];
torso_xyz  = [160.00, 260.00, 320.00];
thigh_len  = 340.00;
shin_len   = 330.00;
foot_xyz   = [210.00, 106.0, 45.00];
shoulder_y = 175.00;
upper_arm  = 230.00;
forearm    = 210.00;
obqr54_tip_w = 33.0;
obqr54_depth = 10.5;

module pelvis_half_assembly() {
    difference() {
        translate([-pelvis_xyz[0]/2, -pelvis_xyz[1]/2, 0]) cube(pelvis_xyz);
        translate([0, 0, -1]) cylinder(h=pelvis_xyz[2]+2, r=26.05); // Central waist_yaw F6808
        for (sy = [-1, 1]) translate([0, sy*hip_offset_y, -1]) cylinder(h=pelvis_xyz[2]+2, r=26.05); // hip_yaw
    }
}

module torso_assembly() {
    translate([-torso_xyz[0]/2, -torso_xyz[1]/2, pelvis_xyz[2] + 40])
        difference() {
            cube(torso_xyz);
            translate([8, 8, 8]) cube([torso_xyz[0]-16, torso_xyz[1]-16, torso_xyz[2]-16]); // Mini-PC + 48V bay
        }
}

module leg_limb(side_y) {
    translate([0, side_y, -thigh_len/2]) cube([64, 64, thigh_len], center=true);
    translate([0, side_y, -thigh_len - shin_len/2]) cube([54, 54, shin_len], center=true);
    translate([25, side_y, -thigh_len - shin_len - foot_xyz[2]/2]) cube(foot_xyz, center=true);
}

module arm_limb(side_y) {
    z0 = pelvis_xyz[2] + torso_xyz[2];
    translate([0, side_y, z0 - upper_arm/2]) cylinder(h=upper_arm, r=28, center=true);
    translate([0, side_y, z0 - upper_arm - forearm/2]) cylinder(h=forearm, r=25, center=true);
}

pelvis_half_assembly();
torso_assembly();
for (sy = [-hip_offset_y, hip_offset_y]) leg_limb(sy);
for (sy = [-shoulder_y, shoulder_y]) arm_limb(sy);
