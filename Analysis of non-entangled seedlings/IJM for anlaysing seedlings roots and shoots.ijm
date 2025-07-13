// Find the original directory and create a new one for quantification results
original_dir = getDirectory("Select a directory");
original_folder_name = File.getName(original_dir);
	

// Check for previous runs results
r_list = newArray();
file_list = getFileList(original_dir);  // Get a list of all files and folders in the directory

// Loop through files to find results of previous macro runs
for (f = 0; f < file_list.length; f++) {                        
    if (startsWith(file_list[f].trim(), "IJM results")) {       // Ensure no leading/trailing spaces
        r_list = Array.concat(r_list, file_list[f]);
	}
}

// Determine if previous results exist and set the directory accordingly
if(r_list.length>0) {
		previous_run = substring(r_list[r_list.length-1], 0, 28);
		previous_run_dir = original_dir + previous_run + File.separator;
}

//create an output directory with a time stamp
getDateAndTime(year, month, dayOfWeek, dayOfMonth, hour, minute, second, msec);    // Get the current date and time components

// Format the month, day, hour, minute, and second to have leading zeros if necessary
month = month + 1;
if (month < 9) {
    month = "0" + month;  // Ensure the month is two digits
}
if (dayOfMonth < 9) {
    dayOfMonth = "0" + dayOfMonth;  // Ensure the day is two digits
}
if (hour < 9) {
    hour = "0" + hour;  // Ensure the hour is two digits
}
if (minute < 9) {
    minute = "0" + minute;  // Ensure the minute is two digits
}
if (second < 9) {
    second = "0" + second;  // Ensure the second is two digits
}

// Create a timestamp string and construct the output directory path
timestamp = "" + year + "" + month + "" + dayOfMonth + "-" + hour + "" + minute + "" + second;  
output_dir = original_dir + "IJM results " + timestamp + File.separator;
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
	run("Close");	// Close the log window if it's open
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
	
    // Create a directory for analysis of each image
	i_dir = output_dir + short_name + File.separator;
	File.makeDirectory(i_dir);
	if(r_list.length>0) {
		previous_i_dir = previous_run_dir + short_name + File.separator;
	}

	//Create masks for complete groups
	
	//Create a drectory for complete seedlings masks and a path for such drectory from  potential previous macro runs
	s_dir = i_dir + "Seedlings_masks" + File.separator;
	File.makeDirectory(s_dir);
	if(r_list.length>0) {
		previous_s_dir = previous_i_dir + "Seedlings_masks" + File.separator;
	}

    // Perform thresholding on uncropped SPIRO photos
	run("Duplicate...", " ");
	rename("Groups");
	run("8-bit");
	run("Subtract Background...", "rolling=50 ");
	setAutoThreshold("Mean no-reset");
	setOption("BlackBackground", true);
	run("Convert to Mask", "method=Mean background=Light calculate black");
	run("Remove Outliers...", "radius=4.5 threshold=50 which=Dark stack");

	//Ask user for the number of groups to be analyzed on the image
	n_groups = 3;
	Dialog.create("Number of groups to be analyzed on the photo");
	Dialog.addNumber("number of groups:", n_groups);
	Dialog.show();
	n_groups = Dialog.getNumber();
	
	
	for (g = 0; g < n_groups; g++) {
		selectWindow("Groups");
		run("Duplicate...", " ");
		
		//Comment out for a quick rerun
		group_name = "AM M ";
		Dialog.create("Group name");
		Dialog.addString("Group name", group_name);
		Dialog.show();
		group_name = Dialog.getString();
		
		//Specify group names for a quick macro rerun. Otherwise comment out
		//if(g==0){group_name = "AM M 469";}
		//if(g==1){group_name = "AM M 468";}
		//if(g==2){group_name = "AM M 626";}

		
		//Create masks for complete seedlings	
	
		s_mask_name = "Masks of seedlings group " + group_name + " " + short_name;
	    seedlings_mask_path = s_dir + s_mask_name + ".png";  
    	print("Processing group " + g+1 + " out of " + n_groups + " : " + group_name + ".");
	    
	    // Check if the mask already exists in previous macro run and if not create it de novo
	    if (r_list.length>0) {
	    	previous_seedlings_mask_path =	previous_s_dir + s_mask_name + ".png"; 
	    	if(File.exists(previous_seedlings_mask_path)) {
		    	open(previous_seedlings_mask_path);
				setOption("BlackBackground", false);
				run("Convert to Mask");
		    } else {
				setBackgroundColor(255, 255, 255);
				setTool("rectangle");
				waitForUser("Group cropping", "Please draw a ROI to select the group " + group_name + " and click ok");
				run("Clear Outside");
				run("To Selection");
				waitForUser("Seedling segmentation", "Please erase all masks not belonging to the group's seedlings and click ok");
				run("Select None");
				run("Options...", "iterations=1 count=1 do=[Fill Holes]");
				run("Options...", "iterations=1 count=1 do=Erode");
				}
		} else {
		    // If r_list.length is 0, we don't check for previous_run_dir and directly create the mask
		    setBackgroundColor(255, 255, 255);
		    setTool("rectangle");
		    waitForUser("Group cropping", "Please draw a ROI to select the group " + group_name + " and click ok");
		    run("Clear Outside");
		    run("To Selection");
		    waitForUser("Seedling segmentation", "Please erase all masks not belonging to the group's seedlings and click ok");
		    run("Select None");
		    run("Options...", "iterations=1 count=1 do=[Fill Holes]");
		    run("Options...", "iterations=1 count=1 do=Erode");
		}
		roiManager("reset");
		run("Set Measurements...", "area bounding redirect=None decimal=3");
		run("Analyze Particles...", "size=0.01-Infinity display clear add");
		
		//Get coordinates for each seelding selection and sort numeraton by x coordinate to be left to right
		maskTitle = getTitle();
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle);
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		 }
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//Give sorted ROIs comprehensive names usable for R analysis
		for (r=0; r<roiManager("count"); r++) {
			roiManager("select", r);
			roiName = "Seedling " + (r + 1) + " group " + group_name + " "  + short_name ; 
			roiManager("Rename", roiName);
		 }
			
		rename(s_mask_name);
		saveAs("PNG",  seedlings_mask_path);	//Save the group mask
		
		roiManager("deselect");
		roiManager("Save", s_dir + s_mask_name + ".zip");	//Save the ROI sets
		
		
		
		
		
	   // Create roots only mask. Start with root maska and then create skeletons of these masks.
		
		r_mask_name = "Masks of roots group " + group_name + " " + short_name;	//Create a directory for roots masks
		r_dir = i_dir + "Roots_masks" + File.separator;
		File.makeDirectory(r_dir);
		if(r_list.length>0) {
			previous_r_dir = previous_i_dir + "Roots_masks" + File.separator;	//Check if there is a directory for roots masks from previous macro runs
		}
		
		Table_r = "Roots lengths";	// Create a table for root lengths
		Table.create(Table_r);
		Column_1 = "Seedling name";
		Column_2 = "Length_cm";
		
	    roots_mask_path = r_dir + r_mask_name + ".png";
 		
 		if (r_list.length>0) {
	    	previous_roots_mask_path =	previous_r_dir + r_mask_name + ".png"; 
	    	if(File.exists(previous_roots_mask_path)) {
		    	open(previous_roots_mask_path);
				setOption("BlackBackground", false);
				run("Convert to Mask");
		    } else {
				selectWindow(s_mask_name + ".png");
				run("Create Selection");
				run("To Selection");	//zoom in on the masks
				run("Select None");
				setTool("rectangle");
				waitForUser("Root segmentation", "Please erase all mask parts not representing roots and click ok");
				}
		} else {
			selectWindow(s_mask_name + ".png");
			run("Create Selection");
			run("To Selection");	//zoom in on the masks
			run("Select None");
			setTool("rectangle");
			waitForUser("Root segmentation", "Please erase all mask parts not representing roots and click ok");
		}

		roiManager("reset");
		run("Select None");
		run("Set Measurements...", "area bounding limit redirect=None decimal=3");
		run("Analyze Particles...", "size=0.001-Infinity display clear add");

		maskTitle = getTitle();	//Get coordinates for each root selection and sort numeraton by x coordinate to be left to right
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle); 
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		}
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//Give ROIs comprehensive names usable for downstream analysis
		for (r=0; r<roiManager("count"); r++) {   
			roiManager("select", r);
			roiName = "Root " + (r + 1) + " group " + group_name + " "  + short_name ;
			roiManager("Rename", roiName);
		}
		roiManager("deselect");
		roiManager("Save", r_dir + r_mask_name + " root ROIs.zip");	//save the root masks ROI sets
		
		rename(r_mask_name);
		saveAs("PNG", roots_mask_path);	//save the root masks
		
		run("Select None");
		run("Options...", "iterations=1 count=1 do=Skeletonize");
		roiManager("reset");
		run("Set Measurements...", "area bounding redirect=None decimal=3");
		run("Analyze Particles...", " display clear add");
		
		//Create root skeletons
		for (r=0; r<roiManager("count"); r++) {
			roiManager("select", r);
			roiName = "Root " + (r + 1) + " group " + group_name + " "  + short_name ; 
			roiManager("Rename", roiName);	//Give ROIs comprehensive names usable for downstream analysis
			run("Clear Results");
			run("Area to Line");
			run("Measure");
			//add root length values to the table
			current_last_row = Table.size(Table_r);
			length = getResult("Length");
			Table.set(Column_1, current_last_row, roiName, Table_r);
			Table.set(Column_2, current_last_row, length, Table_r);
		}

		rename(r_mask_name);
		saveAs("PNG", r_dir + r_mask_name + " skeletons.png");	//Save the roots skeletons
		selectWindow(r_mask_name + " skeletons.png");
		close();
		
		roiManager("deselect");
		roiManager("Save", r_dir + r_mask_name + " skeletons ROI.zip");	//Save the root skeletons ROI sets
		
		Table.save(r_dir + "Root lengths group " + group_name + " " + short_name + ".csv", Table_r);	//Save the root length table
		

		
		
		
		//Create shoots only mask
		
		sh_dir = i_dir + "Shoots_masks" + File.separator; 		//create a drectory for shoots masks
		File.makeDirectory(sh_dir);
		
		Table_sh = "Shoots measurements"; 		// Create the table for shoot measurements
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

		array = newArray(roiManager("count"));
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
		

		maskTitle = getTitle();	//Get coordinates for each shoot selection and sort numeraton by x coordinate to be left to right
		roiManager("List");             
		Table.sort("X", "Overlay Elements of " + maskTitle);
		for (rv = 0; rv < roiManager("count"); rv++) {
			current_index = Table.get("Index", rv, "Overlay Elements of " + maskTitle);
			roiManager("select", current_index);
			roiManager("rename", rv);
		}
		roiManager("Sort");
		selectWindow("Overlay Elements of " + maskTitle);
		run("Close");
		
		//Give ROIs comprehensive names usable for downstream analysis
		for (r=0; r<roiManager("count"); r++) {
			roiManager("select", r);
			roiName = "Shoot " + (r + 1) + " group " + group_name + " "  + short_name ; 
			roiManager("Rename", roiName);
		}
		
		//Save the shoots mask
		sh_mask_name = "Masks of shoots group " + group_name + " " + short_name;
		rename(sh_mask_name);
		saveAs("PNG", sh_dir + sh_mask_name + ".png");
		
		//save the ROI sets
		roiManager("deselect");
		roiManager("Save", sh_dir + sh_mask_name + ".zip");
		
		
		
		//calculate green -blue intensity on the original image. NB! the image must be day
		selectWindow(title);
		run("Duplicate...", "duplicate");
		run("Bio-Formats Windowless Importer",  "open=path");
		run("Split Channels");
		
		for (r=0; r<roiManager("count"); r++) {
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
		
		//Save the table with shoots measurements
		Table.save(sh_dir + " Measurements for shoots group " + group_name + " " + short_name + ".csv", Table_sh);
		
		selectWindow(sh_mask_name + ".png");
		close();
		

	}
	
	//Make sure there are no windows open that would interfere with the next loop iteration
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
saveAs("Text", output_dir + "IJM analysis summary.txt");

