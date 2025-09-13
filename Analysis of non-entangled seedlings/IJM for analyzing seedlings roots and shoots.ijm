
// Find the original directory and create a new one for quantification results
original_dir = getDirectory("Select a directory for analysis");
original_folder_name = File.getName(original_dir);
output_dir = original_dir +"Results" + File.separator;
File.makeDirectory(output_dir);

// Get a list of all files in the directory
file_list = getFileList(original_dir);

// Create a shorter list contiaiing .png files only
image_list = newArray(0);
for(z = 0; z < file_list.length; z++) {
	if(endsWith(file_list[z], ".png")) {
		image_list = Array.concat(image_list, file_list[z]);
	}
}
if (isOpen("Log")){
	selectWindow("Log");
	run("Close");	
	}
print("Detected number of images for analysis: " + image_list.length);

//make sure images are scaled
if (image_list.length > 0) {
	path = original_dir + image_list[0];
	run("Bio-Formats Windowless Importer",  "open=path");
	setTool("line");
	makeLine(2813, 2151, 2632, 2151);
	waitForUser("Scale bar", "Please adjust the scale bar to 1cm and click ok");
	run("Set Scale...", "distance=181 known=1 unit=cm global");
}


//Process all image files in the folder
for (image = 0; image < image_list.length; image++) {
	path = original_dir + image_list[image];
	run("Bio-Formats Windowless Importer",  "open=path");
	print(" ");
	print("Analyzing image " + (image+1) + " out of " + image_list.length + ":");
		      
	// Get the image file title and remove the extension from it    
	title = getTitle();
	a = lengthOf(title);
	b = a-4;
	short_name = substring(title, 0, b);
	print(short_name);
	
	//create a drectory for analysis of each image
	i_dir = output_dir + short_name + File.separator;
	File.makeDirectory(i_dir);

	//create masks fro complete groups
	
	//create a drectory for complete seedlings masks
	s_dir = i_dir + "Seedlings_masks" + File.separator;
	File.makeDirectory(s_dir);

	//run tresholding on uncropped SPIRO photos
	run("Duplicate...", " ");
	rename("Groups");
	run("8-bit");
	run("Subtract Background...", "rolling=50 ");
	setAutoThreshold("Mean no-reset");
	setOption("BlackBackground", true);
	run("Convert to Mask", "method=Mean background=Light calculate black");
	run("Remove Outliers...", "radius=4.5 threshold=50 which=Dark stack");

	//Ask user for the number of groups to be analyzed on the image
	n_groups = 1;
	Dialog.create("Number of groups to be analyzed on the photo");
	Dialog.addNumber("number of groups:", n_groups);
	Dialog.show();
	n_groups = Dialog.getNumber();
	
	
	for (g = 0; g < n_groups; g++) {
		selectWindow("Groups");
		run("Duplicate...", " ");
		
		//comment out for a quick rerun
			group_name = "AM M 670";
			Dialog.create("Group name");
			Dialog.addString("Group name", group_name);
			Dialog.show();
			group_name = Dialog.getString();
		
	//create masks for complete seedlings
	
		// Check if the mask already exists in the folder
		s_mask_name = "Masks of seedlings group " + group_name + " " + short_name;
	    seedlings_mask_path = s_dir + s_mask_name + ".png";  
	    print("Processing group " + g+1 + " out of " + n_groups + " : " + group_name + ".");
	    
	    if (File.exists( seedlings_mask_path)) {
	    open(seedlings_mask_path);
		setOption("BlackBackground", false);
		run("Convert to Mask");
	    } else {
		setBackgroundColor(255, 255, 255);
		setTool("rectangle");
		waitForUser("Group cropping", "Please draw a ROI to select the group " + group_name + " and click ok");
		run("Clear Outside");
		run("To Selection");
		run("Select None");
		run("Options...", "iterations=1 count=1 do=[Fill Holes]");
		run("Options...", "iterations=1 count=1 do=Erode");
	    }
		roiManager("reset");
		run("Set Measurements...", "area bounding redirect=None decimal=3");
		run("Analyze Particles...", "size=0.008-Infinity display clear add");
		waitForUser("Seedling segmentation", "Please erase all masks not belonging to the group's seedlings and click ok");
		//Make sure seedlings are counted left to right: get coordinates for each seelding selection and sort numeraton by x coordinate to be left to right
		maskTitle = getTitle();
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle);
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		 }
		n_of_seedlings = roiManager("count");
		roiManager("Show None");
		roiManager("Show All");
		roiManager("Show All with labels");
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//Give sorted ROIs comprehensive names usable for R analysis
		for (r=0; r<roiManager("count"); r++) {
			roiManager("select", r);
			roiName = "Seedling " + (r + 1) + " group " + group_name + " "  + short_name ; 
			roiManager("Rename", roiName);
		 }
			
		//save the group mask
		rename(s_mask_name);
		saveAs("PNG",  seedlings_mask_path);
		
		//save the ROI sets
		roiManager("deselect");
		roiManager("Save", s_dir + s_mask_name + ".zip");
		
		
	//Create roots only mask
		
		//create a drectory for roots masks
		r_mask_name = "Masks of roots group " + group_name + " " + short_name;
		r_dir = i_dir + "Roots_masks" + File.separator;
		File.makeDirectory(r_dir);
		
		// Create the table for root length
		Table_r = "Roots lengths";
		Table.create(Table_r);
		Column_1 = "Seedling name";
		Column_2 = "Length_cm";
		
		
		// Check if the mask already exists in the folder
	    roots_mask_path = r_dir + r_mask_name + ".png";  
	    
	    if (File.exists(roots_mask_path)) {
	    open(roots_mask_path);
		setOption("BlackBackground", false);
		run("Convert to Mask");
	    } else {
		selectWindow(s_mask_name + ".png");
		//zoom in on the masks
		run("Create Selection");
		run("To Selection");
		run("Select None");
		setTool("rectangle");
		waitForUser("Root segmentation", "Please erase all mask parts not representing roots and click ok");
	    }
		//save the ROI sets
		roiManager("reset");
		run("Select None");
		run("Set Measurements...", "area bounding limit redirect=None decimal=3");
		run("Analyze Particles...", "size=0.001-Infinity display clear add");
		n_of_roots = roiManager("count");
		if (n_of_roots != n_of_seedlings) {
			waitForUser("Root segmentation", "Please make sure that exactly " + n_of_seedlings + " roots are selected and click ok");
		}
		
		//Make sure roots are counted left to right: get coordinates for each seelding selection and sort numeraton by x coordinate to be left to right
		maskTitle = getTitle();
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle);
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		 }
		roiManager("Show None");
		roiManager("Show All");
		roiManager("Show All with labels");
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//Give sorted ROIs comprehensive names usable for R analysis
		for (r=0; r<roiManager("count"); r++) {
		roiManager("select", r);
		roiName = " root " + (r + 1) + " group " + group_name + " "  + short_name ; 
		roiManager("Rename", roiName);  // Rename the ROI in the ROI Manager
		}
				
		roiManager("deselect");
		roiManager("Save", r_dir + r_mask_name + " root ROIs.zip");
		rename(r_mask_name);
		saveAs("PNG", roots_mask_path);
		
		run("Select None");
		run("Options...", "iterations=1 count=1 do=Skeletonize");
		roiManager("reset");
		run("Set Measurements...", "area bounding redirect=None decimal=3");
		run("Analyze Particles...", " display clear add");
		n_of_roots = roiManager("count");
		if (n_of_roots != n_of_seedlings) {
			waitForUser("Root segmentation", "Please make sure that exactly " + n_of_seedlings + " roots are selected and click ok");
		}

		//Make sure roots are counted left to right: get coordinates for each seelding selection and sort numeraton by x coordinate to be left to right
		maskTitle = getTitle();
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle);
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		 }
		roiManager("Show None");
		roiManager("Show All");
		roiManager("Show All with labels");
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//Give sorted ROIs comprehensive names usable for R analysis
		for (r=0; r<roiManager("count"); r++) {
		roiManager("select", r);
		roiName = " root " + (r + 1) + " group " + group_name + " "  + short_name ; 
		roiManager("Rename", roiName);  // Rename the ROI in the ROI Manager
		run("Clear Results");
		run("Area to Line");
		run("Measure");
		//add values to the table
		current_last_row = Table.size(Table_r);
		length = getResult("Length");
		Table.set(Column_1, current_last_row, roiName, Table_r);
		Table.set(Column_2, current_last_row, length, Table_r);
		}
		
		//save the roots mask
		rename(r_mask_name);
		saveAs("PNG", r_dir + r_mask_name + " skeletons.png");
		
		//save the ROI sets
		roiManager("deselect");
		roiManager("Save", r_dir + r_mask_name + " skeletons.zip");
		
		//Save the table
		Table.save(r_dir + r_mask_name + ".csv", Table_r);
		
		selectWindow(r_mask_name + " skeletons.png");
		close();
		
	//Create shoots only mask
		
		//create a drectory for shoots masks
		sh_dir = i_dir + "Shoots_masks" + File.separator;
		File.makeDirectory(sh_dir);
		
		// Create the table for root length
		Table_sh = "Shoots measurements";
		Table.create(Table_sh);
		Column_1 = "Seedling name";
		Column_2 = "Area cm2";
		Column_3 = "Raw IntDen Red";
		Column_4 = "Raw IntDen Green";
		Column_5 = "Raw IntDen Blue";
		
		open(s_dir + s_mask_name + ".png");
		setOption("BlackBackground", false);
		run("Convert to Mask");
		roiManager("Open", r_dir + r_mask_name + " root ROIs.zip");
		count = roiManager("count");
		array = newArray(count);
		  for (i=0; i<array.length; i++) {
		      array[i] = i;
		  }
		roiManager("select", array);
		roiManager("Combine");
        run("Clear");
        run("Select None");
		roiManager("reset");
		run("Set Measurements...", "area bounding redirect=None decimal=3");
		run("Analyze Particles...", "size=0.01-Infinity display clear add");
		n_of_shoots = roiManager("count");
		if (n_of_shoots != n_of_seedlings) {
			waitForUser("Shoot segmentation", "Please make sure that exactly " + n_of_seedlings + " shoots are selected and click ok");
		}
		//Make sure roots are counted left to right: get coordinates for each seelding selection and sort numeraton by x coordinate to be left to right
		maskTitle = getTitle();
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle);
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		 }
		roiManager("Show None");
		roiManager("Show All");
		roiManager("Show All with labels");
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//save the roots mask
		sh_mask_name = "Masks of shoots group " + group_name + " " + short_name;
		rename(sh_mask_name);
		saveAs("PNG", sh_dir + sh_mask_name + ".png");
		
		//calculate green -blue intensity on the original image. NB! the image must be day
		selectWindow(title);
		run("Duplicate...", "duplicate");
		run("Bio-Formats Windowless Importer",  "open=path");
		run("Split Channels");
			
		for (r=0; r<roiManager("count"); r++) {
		roiManager("select", r);
		roiName = " shoot " + (r + 1) + " group " + group_name + " "  + short_name ; 
		roiManager("Rename", roiName);  // Rename the ROI in the ROI Manager
		run("Clear Results");
		current_last_row = Table.size(Table_sh);
		
		//measure intensity in each of the channel
		selectImage("C1-" + title);
		run("Set Measurements...", "area mean integrated redirect=None decimal=3");
		roiManager("select", r);
		run("Measure");
		selectImage("C2-" + title);
		run("Set Measurements...", "area mean integrated redirect=None decimal=3");
		roiManager("select", r);
		run("Measure");
		selectImage("C3-" + title);
		run("Set Measurements...", "area mean integrated redirect=None decimal=3");
		roiManager("select", r);
		run("Measure");
		
		area = getResult("Area");
		red = getResult("RawIntDen",0);
		green = getResult("RawIntDen",1);
		blue = getResult("RawIntDen",2);

		Table.set(Column_1, current_last_row, roiName, Table_sh);
		Table.set(Column_2, current_last_row, area, Table_sh);
		Table.set(Column_3, current_last_row, red, Table_sh);
		Table.set(Column_4, current_last_row, green, Table_sh);
		Table.set(Column_5, current_last_row, blue, Table_sh);
		
		}
		
		selectImage("C1-" + title);
		close();
		selectImage("C2-" + title);
		close();
		selectImage("C3-" + title);
		close();
		
		//save the ROI sets
		roiManager("deselect");
		roiManager("Save", sh_dir + sh_mask_name + ".zip");
		
		//Save the table
		Table.save(sh_dir + sh_mask_name + ".csv", Table_sh);
		
		selectWindow(sh_mask_name + ".png");
		close();
		

	}
	
	if (isOpen("Results")){
	selectWindow("Results");
	run("Close");	
	}
	if (isOpen("Roots lengths")){
	selectWindow("Roots lengths");
	run("Close");	
	}
	if (isOpen("Shoots measurements")){
	selectWindow("Shoots measurements");
	run("Close");	
	}
	
	selectWindow("Groups");
	close();
	run("Close All");
}



run("Close All");
if (isOpen("ROI Manager")){
	selectWindow("ROI Manager");
	run("Close");	
	}

//Print the final message
print(" ");
print("All Done!");
print("Your quantification results are saved in the folder " + output_dir);
print(" "); 
print(" ");
print("Alyona Minina. 2025.");

//Save the log
selectWindow("Log");
saveAs("Text", output_dir + "Analysis summary.txt");

